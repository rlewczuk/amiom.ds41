// SPDX-License-Identifier: Apache-2.0

#include "amiom/moe/hybrid_dispatch.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/error.hpp"
#include "amiom/event.hpp"
#include "amiom/ops/add.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"
#include "moe/moe_internal.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::moe {

using detail::all_mxfp4;
using detail::kCastTileRows;

struct DoubleBufferedPrefillH2d::Impl {
    struct Stage {
        std::array<Tensor, 3> weights;  // U8 slabs, one expert each
        Tensor picks;                   // I32 [max_rows, top_k]
        Tensor router_weights;          // F32 [max_rows, top_k]
        std::vector<std::int32_t> picks_host;
        std::vector<float> weights_host;
        std::unique_ptr<Event> dma_done;
        std::unique_ptr<Event> compute_done;
        bool compute_pending = false;  // compute_done recorded but not yet synchronized
        std::int32_t expert = -1;      // expert currently/crossing this stage
    };

    struct Rank {
        Device* device = nullptr;
        std::vector<Stage> stages;
        Tensor accum;        // F32 [max_rows, dim]
        Tensor tmp;          // F32 [max_rows, dim]
        Tensor cast_expand;  // F32 [tile_rows, 4, dim]
        Tensor scratch;      // U8 [max workspace]
    };

    std::vector<Device*> devices;
    std::vector<model::LayerExpertFormat> formats;
    MoeShape shape{};
    int max_rows = 0;
    int stages_per_rank = 0;
    int world_size = 0;
    std::array<std::size_t, 3> max_slice{};
    std::vector<Rank> ranks;
    std::vector<std::uint8_t> accum_used;
    PrefillH2dStats stats{};

    Impl(
        std::span<Device* const> devs,
        const model::ExpertSlotTable& slots,
        const MoeShape& sh,
        int max_rows_in,
        int stages_in) :
        devices(devs.begin(), devs.end()),
        shape(sh),
        max_rows(max_rows_in),
        stages_per_rank(stages_in),
        world_size(static_cast<int>(devs.size())) {
        if (shape.layers < 1 || shape.experts < 1 || shape.k < 1 || shape.dim < 1 || shape.inter < 1 ||
            !(shape.swiglu_limit > 0.0f) || !std::isfinite(shape.swiglu_limit)) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: invalid MoeShape");
        }
        if (world_size != 1 && world_size != 2 && world_size != 4) {
            throw std::invalid_argument(
                "DoubleBufferedPrefillH2d: world_size must be 1, 2, or 4 (got " + std::to_string(world_size) + ")");
        }
        if (max_rows < 1) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: max_rows must be positive");
        }
        if (stages_per_rank < 2 || stages_per_rank > 8) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: stages_per_rank must be in [2, 8]");
        }
        if (slots.world_size != world_size) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: slots.world_size does not match devices");
        }
        if (slots.num_layers != shape.layers || slots.num_experts != shape.experts) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: slots layers/experts do not match MoeShape");
        }
        if (static_cast<int>(slots.layer_formats.size()) != shape.layers) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: slots.layer_formats size mismatch");
        }
        for (std::size_t r = 0; r < devices.size(); ++r) {
            if (devices[r] == nullptr) {
                throw std::invalid_argument("DoubleBufferedPrefillH2d: null Device* at rank " + std::to_string(r));
            }
        }
        formats = slots.layer_formats;
        for (const model::LayerExpertFormat& fmt : formats) {
            detail::validate_expert_format("DoubleBufferedPrefillH2d", fmt, shape);
            for (std::size_t m = 0; m < 3u; ++m) {
                max_slice[m] = std::max(max_slice[m], fmt.matrix_slice_bytes[m]);
            }
        }

        std::size_t max_workspace = 0u;
        const std::size_t top_k = static_cast<std::size_t>(shape.k);
        const std::size_t dim = static_cast<std::size_t>(shape.dim);
        const std::size_t inter = static_cast<std::size_t>(shape.inter);
        for (const model::LayerExpertFormat& fmt : formats) {
            const std::size_t ws = all_mxfp4(fmt)
                                       ? ops::moe_mxfp4_workspace_bytes(
                                             static_cast<std::size_t>(max_rows), top_k, dim, inter, /*num_experts=*/1u)
                                       : ops::moe_ggml_workspace_bytes(
                                             fmt.matrix_dtypes[0],
                                             fmt.matrix_dtypes[1],
                                             fmt.matrix_dtypes[2],
                                             static_cast<std::size_t>(max_rows),
                                             top_k,
                                             dim,
                                             inter,
                                             /*num_experts=*/1u);
            max_workspace = std::max(max_workspace, ws);
        }

        ranks.resize(devices.size());
        const std::size_t cast_rows = std::min<std::size_t>(static_cast<std::size_t>(max_rows), kCastTileRows);
        for (std::size_t r = 0; r < devices.size(); ++r) {
            Device& dev = *devices[r];
            Rank& rank = ranks[r];
            rank.device = &dev;
            rank.accum = create_device_tensor(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::F32, dev);
            rank.tmp = create_device_tensor(Shape{static_cast<std::size_t>(max_rows), dim}, DataType::F32, dev);
            rank.cast_expand = create_device_tensor(Shape{cast_rows, 4u, dim}, DataType::F32, dev);
            rank.scratch = create_device_tensor(Shape{std::max<std::size_t>(max_workspace, 1u)}, DataType::U8, dev);
            rank.stages.resize(static_cast<std::size_t>(stages_per_rank));
            for (Stage& stage : rank.stages) {
                for (std::size_t m = 0; m < 3u; ++m) {
                    stage.weights[m] = create_device_tensor(Shape{max_slice[m]}, DataType::U8, dev);
                }
                stage.picks =
                    create_device_tensor(Shape{static_cast<std::size_t>(max_rows), top_k}, DataType::I32, dev);
                stage.router_weights =
                    create_device_tensor(Shape{static_cast<std::size_t>(max_rows), top_k}, DataType::F32, dev);
                stage.picks_host.resize(static_cast<std::size_t>(max_rows) * top_k);
                stage.weights_host.resize(static_cast<std::size_t>(max_rows) * top_k);
                stage.dma_done = std::make_unique<Event>(dev, /*enable_timing=*/false);
                stage.compute_done = std::make_unique<Event>(dev, /*enable_timing=*/false);
            }
        }
        accum_used.assign(devices.size(), 0u);
    }

    void execute(const PrefillH2dArgs& args) {
        if (args.layer < 0 || args.layer >= shape.layers) {
            throw std::out_of_range("DoubleBufferedPrefillH2d: layer out of range");
        }
        const std::size_t R = static_cast<std::size_t>(args.bucket_rows);
        const auto active = static_cast<std::size_t>(args.active_rows);
        const auto top_k = static_cast<std::size_t>(shape.k);
        const auto dim = static_cast<std::size_t>(shape.dim);
        const auto inter = static_cast<std::size_t>(shape.inter);
        if (args.active_rows < 0 || args.bucket_rows < args.active_rows || args.bucket_rows < 0) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: invalid active_rows/bucket_rows");
        }
        if (R > static_cast<std::size_t>(max_rows)) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: bucket_rows exceeds max_rows");
        }
        if (args.top_k != shape.k) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: top_k mismatch");
        }
        if (args.picks_host.size() < R * top_k || args.weights_host.size() < R * top_k) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: picks/weights host spans too small");
        }
        if (args.cold_out_per_rank.size() != static_cast<std::size_t>(world_size)) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: cold_out_per_rank size mismatch");
        }
        if (!args.ffn_x_per_rank.empty() && args.ffn_x_per_rank.size() != static_cast<std::size_t>(world_size)) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: ffn_x_per_rank size mismatch");
        }
        if (args.ffn_x_per_rank.empty() && args.ffn_x_device == nullptr) {
            throw std::invalid_argument("DoubleBufferedPrefillH2d: ffn_x_per_rank and ffn_x_device are both empty");
        }
        for (int r = 0; r < world_size; ++r) {
            const Tensor& x =
                args.ffn_x_per_rank.empty() ? *args.ffn_x_device : args.ffn_x_per_rank[static_cast<std::size_t>(r)];
            if (!x.buffer() || x.device().ordinal() != devices[static_cast<std::size_t>(r)]->ordinal() ||
                x.dtype() != DataType::BF16 || x.shape() != Shape{R, dim}) {
                throw std::invalid_argument(
                    "DoubleBufferedPrefillH2d: invalid ffn_x tensor for rank " + std::to_string(r));
            }
            Tensor& out = args.cold_out_per_rank[static_cast<std::size_t>(r)];
            if (!out.buffer() || out.device().ordinal() != devices[static_cast<std::size_t>(r)]->ordinal() ||
                out.byte_size() < R * dim * sizeof(std::uint16_t)) {
                throw std::invalid_argument(
                    "DoubleBufferedPrefillH2d: invalid cold_out tensor for rank " + std::to_string(r));
            }
        }
        for (const PrefillExpertRecord& rec : args.experts) {
            if (rec.data == nullptr) {
                throw std::invalid_argument("DoubleBufferedPrefillH2d: null expert record");
            }
            if (rec.expert < 0 || rec.expert >= shape.experts) {
                throw std::out_of_range("DoubleBufferedPrefillH2d: expert out of range");
            }
        }

        std::vector<std::vector<std::size_t>> rank_experts(static_cast<std::size_t>(world_size));
        for (std::size_t i = 0; i < args.experts.size(); ++i) {
            rank_experts[i % static_cast<std::size_t>(world_size)].push_back(i);
        }

        const std::size_t live_entries = active * top_k;
        const std::size_t total_entries = R * top_k;
        const model::LayerExpertFormat& fmt = formats[static_cast<std::size_t>(args.layer)];
        const std::uint64_t expert_bytes =
            fmt.matrix_slice_bytes[0] + fmt.matrix_slice_bytes[1] + fmt.matrix_slice_bytes[2];

        if (args.reset_accum) {
            std::fill(accum_used.begin(), accum_used.end(), 0u);
        }

        std::uint64_t dma_records = 0;
        std::uint64_t compute_records = 0;
        std::uint32_t max_concurrent = 0;
        const std::size_t cast_rows = std::min<std::size_t>(static_cast<std::size_t>(max_rows), kCastTileRows);
        const auto emit_trace = [&](PrefillStageEvent::Kind kind, int rank, std::size_t stage, std::int32_t expert) {
            if (args.trace != nullptr) {
                args.trace->push_back(PrefillStageEvent{kind, rank, static_cast<int>(stage), expert});
            }
        };

        // A failed batch must not return while a transfer or compute stream still reads Host Cache slot memory.
        struct SyncStreamsOnError {
            Impl& impl;
            const PrefillH2dArgs& args;
            bool ok = false;
            ~SyncStreamsOnError() {
                if (ok) {
                    return;
                }
                for (int r = 0; r < impl.world_size; ++r) {
                    Device& dev = *impl.devices[static_cast<std::size_t>(r)];
                    Stream& xfer = dev.transfer_stream();
                    Stream* comp = &dev.compute_stream();
                    if (r == 0 && args.compute_stream_rank0 != nullptr) {
                        comp = args.compute_stream_rank0;
                    }
                    try {
                        xfer.synchronize();
                    } catch (...) {  // NOLINT(bugprone-empty-catch) -- noexcept destructor cleanup
                    }
                    try {
                        comp->synchronize();
                    } catch (...) {  // NOLINT(bugprone-empty-catch) -- noexcept destructor cleanup
                    }
                }
            }
        } sync_on_error{*this, args};

        for (int r = 0; r < world_size; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            Rank& rank = ranks[ru];
            Device& dev = *rank.device;
            const Tensor& x = args.ffn_x_per_rank.empty() ? *args.ffn_x_device : args.ffn_x_per_rank[ru];
            Stream& comp =
                (r == 0 && args.compute_stream_rank0 != nullptr) ? *args.compute_stream_rank0 : dev.compute_stream();
            Stream& xfer = dev.transfer_stream();
            const auto& list = rank_experts[ru];
            if (args.reset_accum) {
                amiom::detail::ScopedDevice guard(dev.ordinal());
                AMIOM_HIP_CHECK(hipMemsetAsync(rank.accum.data(), 0, R * dim * sizeof(float), comp.raw()));
            }
            if (!list.empty()) {
                accum_used[ru] = 1u;
            }
            std::uint32_t rank_max_active = 0;
            std::array<std::uint8_t, 8> stage_in_flight{};
            const auto count_in_flight = [&]() {
                std::uint32_t n = 0;
                for (std::size_t s = 0; s < rank.stages.size(); ++s) {
                    n += stage_in_flight[s] != 0u ? 1u : 0u;
                }
                return n;
            };
            const auto release_stage = [&](std::size_t stage_idx) {
                if (stage_in_flight[stage_idx] == 0u) {
                    return;
                }
                Stage& old = rank.stages[stage_idx];
                old.compute_done->synchronize();
                emit_trace(PrefillStageEvent::Kind::compute_synchronized, r, stage_idx, old.expert);
                old.compute_pending = false;
                stage_in_flight[stage_idx] = 0u;
            };

            for (std::size_t j = 0; j < list.size(); ++j) {
                const std::size_t stage_idx = j % rank.stages.size();
                Stage& stage = rank.stages[stage_idx];
                const PrefillExpertRecord& rec = args.experts[list[j]];
                // Host staging and the device stage are reused only after the previous compute finished.
                release_stage(stage_idx);
                stage.expert = rec.expert;

                // Build this expert's per-row pick mask (0) / skip (-1) and router weights.
                std::fill(
                    stage.picks_host.begin(),
                    stage.picks_host.begin() + static_cast<std::ptrdiff_t>(total_entries),
                    -1);
                std::fill(
                    stage.weights_host.begin(),
                    stage.weights_host.begin() + static_cast<std::ptrdiff_t>(total_entries),
                    0.0f);
                for (std::size_t idx = 0; idx < live_entries; ++idx) {
                    if (args.picks_host[idx] == rec.expert) {
                        stage.picks_host[idx] = 0;
                        stage.weights_host[idx] = args.weights_host[idx];
                    }
                }
                Tensor picks_view = stage.picks.view(0u, Shape{R, top_k}, DataType::I32);
                Tensor weights_view = stage.router_weights.view(0u, Shape{R, top_k}, DataType::F32);
                copy_to_device(
                    xfer,
                    std::as_bytes(std::span<const std::int32_t>{stage.picks_host.data(), total_entries}),
                    picks_view,
                    0u);
                copy_to_device(
                    xfer,
                    std::as_bytes(std::span<const float>{stage.weights_host.data(), total_entries}),
                    weights_view,
                    0u);

                const std::byte* record = rec.data;
                std::size_t record_offset = 0u;
                for (std::size_t m = 0; m < 3u; ++m) {
                    const std::size_t slice = fmt.matrix_slice_bytes[m];
                    copy_to_device(
                        xfer, std::span<const std::byte>{record + record_offset, slice}, stage.weights[m], 0u);
                    record_offset += slice;
                }
                stage.dma_done->record(xfer);
                ++dma_records;
                stage_in_flight[stage_idx] = 1u;
                rank_max_active = std::max(rank_max_active, count_in_flight());
                emit_trace(PrefillStageEvent::Kind::dma_enqueued, r, stage_idx, rec.expert);
                stage.dma_done->wait(comp);

                Tensor w1 = stage.weights[0].view(0u, Shape{1u, inter, dim}, fmt.matrix_dtypes[0]);
                Tensor w3 = stage.weights[1].view(0u, Shape{1u, inter, dim}, fmt.matrix_dtypes[1]);
                Tensor w2 = stage.weights[2].view(0u, Shape{1u, dim, inter}, fmt.matrix_dtypes[2]);
                Tensor tmp_view = rank.tmp.view(0u, Shape{R, dim}, DataType::F32);
                Tensor accum_view = rank.accum.view(0u, Shape{R, dim}, DataType::F32);
                detail::launch_moe(
                    shape, fmt, x, w1, w3, w2, picks_view, weights_view, tmp_view, rank.scratch, 1u, comp);
                ops::add(accum_view, tmp_view, accum_view, &comp);
                stage.compute_done->record(comp);
                stage.compute_pending = true;
                emit_trace(PrefillStageEvent::Kind::compute_enqueued, r, stage_idx, rec.expert);
                ++compute_records;
            }
            max_concurrent = std::max(max_concurrent, rank_max_active);
        }
        if (args.finalize) {
            for (int r = 0; r < world_size; ++r) {
                const auto ru = static_cast<std::size_t>(r);
                Device& dev = *devices[ru];
                Rank& rank = ranks[ru];
                Stream& comp = (r == 0 && args.compute_stream_rank0 != nullptr) ? *args.compute_stream_rank0
                                                                                : dev.compute_stream();
                Tensor& out = args.cold_out_per_rank[ru];
                if (accum_used[ru] != 0u) {
                    // Cast the per-rank F32 accumulation once into cold_out_per_rank[r].
                    Tensor accum_view = rank.accum.view(0u, Shape{R, dim}, DataType::F32);
                    detail::cast_f32_to_bf16(accum_view, rank.cast_expand, out, R, dim, cast_rows, comp);
                } else {
                    const std::size_t bytes = R * dim * sizeof(std::uint16_t);
                    if (bytes > 0u) {
                        amiom::detail::ScopedDevice guard(dev.ordinal());
                        AMIOM_HIP_CHECK(hipMemsetAsync(out.data(), 0, bytes, comp.raw()));
                    }
                }
            }
        }
        // All ranks have been enqueued concurrently; synchronize once all H2D/compute pipelines finish so the
        // persistent per-stage host metadata buffers are safe to rewrite on the next execute().
        for (int r = 0; r < world_size; ++r) {
            Device& dev = *devices[static_cast<std::size_t>(r)];
            Stream& comp =
                (r == 0 && args.compute_stream_rank0 != nullptr) ? *args.compute_stream_rank0 : dev.compute_stream();
            comp.synchronize();
            auto& stages = ranks[static_cast<std::size_t>(r)].stages;
            for (std::size_t s = 0; s < stages.size(); ++s) {
                Stage& stage = stages[s];
                if (stage.compute_pending) {
                    emit_trace(PrefillStageEvent::Kind::compute_synchronized, r, s, stage.expert);
                    stage.compute_pending = false;
                }
            }
        }
        sync_on_error.ok = true;

        stats.experts += args.experts.size();
        stats.h2d_bytes += expert_bytes * args.experts.size();
        stats.dma_event_records += dma_records;
        stats.compute_event_records += compute_records;
        stats.max_concurrent_stages = std::max(stats.max_concurrent_stages, max_concurrent);
        // All sources are Host Cache slot memory and all outputs are device tensors: no host activation copy.
    }
};

DoubleBufferedPrefillH2d::DoubleBufferedPrefillH2d(
    std::span<Device* const> devices,
    const model::ExpertSlotTable& slots,
    const MoeShape& shape,
    int max_rows,
    int stages_per_rank) :
    impl_(std::make_unique<Impl>(devices, slots, shape, max_rows, stages_per_rank)) {}

DoubleBufferedPrefillH2d::~DoubleBufferedPrefillH2d() = default;

void DoubleBufferedPrefillH2d::execute(const PrefillH2dArgs& args) { impl_->execute(args); }

const PrefillH2dStats& DoubleBufferedPrefillH2d::stats() const noexcept { return impl_->stats; }

void DoubleBufferedPrefillH2d::reset_stats() noexcept { impl_->stats = PrefillH2dStats{}; }

}  // namespace amiom::moe
