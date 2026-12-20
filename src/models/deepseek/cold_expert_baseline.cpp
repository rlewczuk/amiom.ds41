// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/cold_expert_baseline.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/error.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/ops/add.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "amiom/ops/moe_mxfp4.hpp"
#include "amiom/ops/stream_mean.hpp"
#include "models/deepseek/backbone.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::model::detail {

void validate_baseline_cold_expert_config(const BaselineColdExpertConfig& cfg) {
    if (cfg.staging_slots < kMinBaselineStagingSlots || cfg.staging_slots > kMaxBaselineStagingSlots) {
        throw std::invalid_argument(
            "BaselineColdExpertConfig: staging_slots (" + std::to_string(cfg.staging_slots) + ") must be in [" +
            std::to_string(kMinBaselineStagingSlots) + ", " + std::to_string(kMaxBaselineStagingSlots) + "]");
    }
    if (cfg.max_rows == 0u) {
        throw std::invalid_argument("BaselineColdExpertConfig: max_rows must be positive");
    }
    if (!std::isfinite(cfg.swiglu_limit)) {
        throw std::invalid_argument("BaselineColdExpertConfig: swiglu_limit must be finite");
    }
}

}  // namespace amiom::model::detail

namespace amiom::model {

namespace {
constexpr std::size_t kCastTileRows = 64u;
}  // namespace

struct BaselineColdExpertHook::Impl {
    const GgufSet* gguf = nullptr;
    const ExpertSlotTable* expert_slots = nullptr;
    ModelArgs args;
    Device* dev = nullptr;
    BaselineColdExpertConfig cfg{};
    BaselineColdExpertStats stats{};

    // Small preallocated GPU staging buffers on rank 0 (1..8 expert slots).
    Tensor stage_w1_slab;      // U8 [staging_slots * max_w1_slice_bytes]
    Tensor stage_w3_slab;      // U8 [staging_slots * max_w3_slice_bytes]
    Tensor stage_w2_slab;      // U8 [staging_slots * max_w2_slice_bytes]
    Tensor stage_picks_dev;    // I32 [max_rows, top_k]
    Tensor stage_weights_dev;  // F32 [max_rows, top_k]
    Tensor stage_active_dev;   // I32 [1]
    Tensor stage_accum_f32;    // F32 [max_rows, dim] (exact F32 multi-chunk sum)
    Tensor stage_tmp_f32;      // F32 [max_rows, dim]
    Tensor stage_cast_expand;  // F32 [min(max_rows, 64), 4, dim] (F32->BF16 cast tile)
    Tensor moe_scratch;        // U8 [max_moe_scratch_bytes]

    // Single reusable O_DIRECT read buffer (zero host RAM mirror).
    io::AlignedBuffer read_buf;
    std::vector<std::int32_t> unique_cold;
    std::vector<std::int32_t> stage_picks_host;
};

BaselineColdExpertHook::BaselineColdExpertHook(
    const GgufSet* gguf,
    const ExpertSlotTable& expert_slots,
    const ModelArgs& args,
    Device* rank0_device,
    const BaselineColdExpertConfig& cfg) :
    impl_(std::make_unique<Impl>()) {
    detail::validate_baseline_cold_expert_config(cfg);
    if (args.dim <= 0 || args.moe_inter_dim <= 0 || args.n_activated_experts <= 0) {
        throw std::invalid_argument("BaselineColdExpertHook: ModelArgs dim, moe_inter_dim, top_k must be positive");
    }

    impl_->gguf = gguf;
    impl_->expert_slots = &expert_slots;
    impl_->args = args;
    impl_->dev = rank0_device;
    impl_->cfg = cfg;

    const auto top_k = static_cast<std::size_t>(args.n_activated_experts);
    impl_->stage_picks_host.resize(cfg.max_rows * top_k, -1);

    if (gguf == nullptr || rank0_device == nullptr) {
        return;
    }

    const auto dim = static_cast<std::size_t>(args.dim);
    const auto inter = static_cast<std::size_t>(args.moe_inter_dim);
    const auto slots = static_cast<std::size_t>(cfg.staging_slots);

    std::size_t max_w1_slice = 0u;
    std::size_t max_w3_slice = 0u;
    std::size_t max_w2_slice = 0u;
    std::size_t max_moe_ws = 0u;

    const int n_layers = static_cast<int>(expert_slots.layer_formats.size());
    for (int l = 0; l < n_layers; ++l) {
        const LayerExpertFormat& fmt = expert_slots.layer_formats[static_cast<std::size_t>(l)];
        max_w1_slice = std::max(max_w1_slice, fmt.matrix_slice_bytes[0]);
        max_w3_slice = std::max(max_w3_slice, fmt.matrix_slice_bytes[1]);
        max_w2_slice = std::max(max_w2_slice, fmt.matrix_slice_bytes[2]);

        const bool all_mxfp4 = (fmt.matrix_dtypes[0] == DataType::MXFP4) && (fmt.matrix_dtypes[1] == DataType::MXFP4) &&
                               (fmt.matrix_dtypes[2] == DataType::MXFP4);
        const std::size_t ws = all_mxfp4 ? ops::moe_mxfp4_workspace_bytes(cfg.max_rows, top_k, dim, inter, slots)
                                         : ops::moe_ggml_workspace_bytes(
                                               fmt.matrix_dtypes[0],
                                               fmt.matrix_dtypes[1],
                                               fmt.matrix_dtypes[2],
                                               cfg.max_rows,
                                               top_k,
                                               dim,
                                               inter,
                                               slots);
        max_moe_ws = std::max(max_moe_ws, ws);
    }

    if (max_w1_slice == 0u || max_w3_slice == 0u || max_w2_slice == 0u) {
        throw std::invalid_argument("BaselineColdExpertHook: expert_slots.layer_formats has zero slice bytes");
    }

    const std::size_t max_single_slice = std::max({max_w1_slice, max_w3_slice, max_w2_slice});
    impl_->read_buf.resize(max_single_slice + 2u * io::AlignedBuffer::alignment);
    impl_->stats.host_read_buf_bytes = impl_->read_buf.size();

    Device& dev = *rank0_device;
    const std::size_t cast_rows = std::min(cfg.max_rows, kCastTileRows);
    impl_->stage_w1_slab = create_device_tensor(Shape{slots * max_w1_slice}, DataType::U8, dev);
    impl_->stage_w3_slab = create_device_tensor(Shape{slots * max_w3_slice}, DataType::U8, dev);
    impl_->stage_w2_slab = create_device_tensor(Shape{slots * max_w2_slice}, DataType::U8, dev);
    impl_->stage_picks_dev = create_device_tensor(Shape{cfg.max_rows, top_k}, DataType::I32, dev);
    impl_->stage_weights_dev = create_device_tensor(Shape{cfg.max_rows, top_k}, DataType::F32, dev);
    impl_->stage_active_dev = create_device_tensor(Shape{1u}, DataType::I32, dev);
    impl_->stage_accum_f32 = create_device_tensor(Shape{cfg.max_rows, dim}, DataType::F32, dev);
    impl_->stage_tmp_f32 = create_device_tensor(Shape{cfg.max_rows, dim}, DataType::F32, dev);
    impl_->stage_cast_expand = create_device_tensor(Shape{cast_rows, 4u, dim}, DataType::F32, dev);
    impl_->moe_scratch = create_device_tensor(Shape{std::max<std::size_t>(max_moe_ws, 1u)}, DataType::U8, dev);

    impl_->stats.staging_vram_bytes = impl_->stage_w1_slab.byte_size() + impl_->stage_w3_slab.byte_size() +
                                      impl_->stage_w2_slab.byte_size() + impl_->stage_picks_dev.byte_size() +
                                      impl_->stage_weights_dev.byte_size() + impl_->stage_active_dev.byte_size() +
                                      impl_->stage_accum_f32.byte_size() + impl_->stage_tmp_f32.byte_size() +
                                      impl_->stage_cast_expand.byte_size() + impl_->moe_scratch.byte_size();
}

BaselineColdExpertHook::~BaselineColdExpertHook() = default;
BaselineColdExpertHook::BaselineColdExpertHook(BaselineColdExpertHook&&) noexcept = default;
BaselineColdExpertHook& BaselineColdExpertHook::operator=(BaselineColdExpertHook&&) noexcept = default;

void BaselineColdExpertHook::dispatch(const ColdExpertDispatchArgs& args) {
    Impl& im = *impl_;
    ++im.stats.dispatches;

    detail::remap_local_hot_into(
        *im.expert_slots,
        args.layer,
        args.active_rows,
        args.bucket_rows,
        args.top_k,
        args.picks_host,
        args.local_hot_ids_host_out,
        im.unique_cold);

    if (args.cold_out_rank0 == nullptr) {
        if (!im.unique_cold.empty()) {
            throw std::invalid_argument(
                "BaselineColdExpertHook::dispatch: cold_out_rank0 is null but cold experts were picked");
        }
        return;
    }

    if (im.dev == nullptr) {
        throw std::invalid_argument("BaselineColdExpertHook::dispatch: rank0_device is null");
    }
    Device& dev = *im.dev;
    Stream& stream = (args.compute_stream_rank0 != nullptr) ? *args.compute_stream_rank0 : dev.compute_stream();

    if (im.unique_cold.empty()) {
        amiom::detail::ScopedDevice guard(dev.ordinal());
        AMIOM_HIP_CHECK(hipMemsetAsync(args.cold_out_rank0->data(), 0, args.cold_out_rank0->byte_size(), stream.raw()));
        return;
    }

    if (im.gguf == nullptr) {
        throw std::runtime_error("BaselineColdExpertHook::dispatch: cold expert picked but GgufSet is null");
    }
    if (args.ffn_x_device == nullptr) {
        throw std::invalid_argument("BaselineColdExpertHook::dispatch: ffn_x_device is null");
    }
    if (static_cast<std::size_t>(args.bucket_rows) > im.cfg.max_rows) {
        throw std::invalid_argument(
            "BaselineColdExpertHook::dispatch: bucket_rows (" + std::to_string(args.bucket_rows) +
            ") exceeds max_rows (" + std::to_string(im.cfg.max_rows) + ")");
    }
    if (args.top_k != im.args.n_activated_experts) {
        throw std::invalid_argument("BaselineColdExpertHook::dispatch: top_k mismatch");
    }

    const auto R = static_cast<std::size_t>(args.bucket_rows);
    const auto top_k = static_cast<std::size_t>(args.top_k);
    const auto dim = static_cast<std::size_t>(im.args.dim);
    const auto inter = static_cast<std::size_t>(im.args.moe_inter_dim);
    const LayerExpertFormat& fmt = im.expert_slots->layer_formats[static_cast<std::size_t>(args.layer)];
    const bool all_mxfp4 = (fmt.matrix_dtypes[0] == DataType::MXFP4) && (fmt.matrix_dtypes[1] == DataType::MXFP4) &&
                           (fmt.matrix_dtypes[2] == DataType::MXFP4);

    // Upload router weights and active_rows once for this layer dispatch.
    Tensor weights_view = im.stage_weights_dev.view(0u, Shape{R, top_k}, DataType::F32);
    copy_to_device(stream, std::as_bytes(args.weights_host.subspan(0u, R * top_k)), weights_view, 0u);
    const std::array<std::int32_t, 1> active_arr{args.active_rows};
    copy_to_device(stream, std::as_bytes(std::span<const std::int32_t>{active_arr}), im.stage_active_dev, 0u);
    stream.synchronize();

    Tensor picks_view = im.stage_picks_dev.view(0u, Shape{R, top_k}, DataType::I32);
    const std::size_t total_cold = im.unique_cold.size();
    const std::size_t max_slots = static_cast<std::size_t>(im.cfg.staging_slots);
    const bool multi_chunk = (total_cold > max_slots);
    const std::size_t live_entries = static_cast<std::size_t>(args.active_rows) * top_k;

    Tensor accum_f32_view = im.stage_accum_f32.view(0u, Shape{R, dim}, DataType::F32);
    Tensor tmp_f32_view = im.stage_tmp_f32.view(0u, Shape{R, dim}, DataType::F32);

    for (std::size_t c0 = 0u; c0 < total_cold; c0 += max_slots) {
        const std::size_t batch_k = std::min(max_slots, total_cold - c0);

        // Stream batch_k unique Cold Experts directly from GGUF via single reusable AlignedBuffer.
        for (std::size_t s = 0u; s < batch_k; ++s) {
            const int eid = im.unique_cold[c0 + s];

            const auto b_gate = im.gguf->read(im.gguf->expert_slice(args.layer, Matrix::gate, eid), im.read_buf);
            copy_to_device(stream, b_gate, im.stage_w1_slab, s * fmt.matrix_slice_bytes[0]);
            stream.synchronize();

            const auto b_up = im.gguf->read(im.gguf->expert_slice(args.layer, Matrix::up, eid), im.read_buf);
            copy_to_device(stream, b_up, im.stage_w3_slab, s * fmt.matrix_slice_bytes[1]);
            stream.synchronize();

            const auto b_down = im.gguf->read(im.gguf->expert_slice(args.layer, Matrix::down, eid), im.read_buf);
            copy_to_device(stream, b_down, im.stage_w2_slab, s * fmt.matrix_slice_bytes[2]);
            stream.synchronize();

            ++im.stats.cold_expert_loads;
            im.stats.cold_bytes_read += b_gate.size() + b_up.size() + b_down.size();
        }
        im.stats.host_read_buf_bytes = std::max(im.stats.host_read_buf_bytes, im.read_buf.size());

        // Remap picks_host for this staging chunk: matched cold expert -> slot s, else -1.
        std::fill_n(im.stage_picks_host.data(), R * top_k, -1);
        for (std::size_t idx = 0u; idx < live_entries; ++idx) {
            const std::int32_t eid = args.picks_host[idx];
            for (std::size_t s = 0u; s < batch_k; ++s) {
                if (eid == im.unique_cold[c0 + s]) {
                    im.stage_picks_host[idx] = static_cast<std::int32_t>(s);
                    break;
                }
            }
        }
        copy_to_device(
            stream,
            std::as_bytes(std::span<const std::int32_t>{im.stage_picks_host.data(), R * top_k}),
            picks_view,
            0u);

        Tensor w1_view = im.stage_w1_slab.view(0u, Shape{batch_k, inter, dim}, fmt.matrix_dtypes[0]);
        Tensor w3_view = im.stage_w3_slab.view(0u, Shape{batch_k, inter, dim}, fmt.matrix_dtypes[1]);
        Tensor w2_view = im.stage_w2_slab.view(0u, Shape{batch_k, dim, inter}, fmt.matrix_dtypes[2]);
        Tensor& target_out = !multi_chunk ? *args.cold_out_rank0 : ((c0 == 0u) ? accum_f32_view : tmp_f32_view);

        if (all_mxfp4) {
            ops::moe_mxfp4(
                *args.ffn_x_device,
                w1_view,
                w3_view,
                w2_view,
                picks_view,
                weights_view,
                target_out,
                im.moe_scratch,
                ops::MoeMxfp4Params{
                    .swiglu_limit = im.cfg.swiglu_limit,
                    .num_experts = batch_k,
                    .active_tokens = &im.stage_active_dev,
                },
                &stream);
        } else {
            ops::moe_ggml(
                *args.ffn_x_device,
                w1_view,
                w3_view,
                w2_view,
                picks_view,
                weights_view,
                target_out,
                im.moe_scratch,
                ops::MoeGgmlParams{
                    .swiglu_limit = im.cfg.swiglu_limit,
                    .num_experts = batch_k,
                    .active_tokens = &im.stage_active_dev,
                },
                &stream);
        }

        if (multi_chunk && c0 > 0u) {
            ops::add(accum_f32_view, tmp_f32_view, accum_f32_view, &stream);
        }

        // Ensure staging slabs and stage_picks_host are consumed before overwriting in the next chunk.
        if (c0 + batch_k < total_cold) {
            stream.synchronize();
        }
    }

    if (multi_chunk) {
        // Exact F32 -> BF16 cast via tiled stream_expand + stream_mean (zero custom cast kernel).
        const std::size_t tile_cap = im.stage_cast_expand.shape()[0];
        for (std::size_t row = 0u; row < R; row += tile_cap) {
            const std::size_t cnt = std::min(tile_cap, R - row);
            Tensor src_tile = accum_f32_view.view(row * dim * sizeof(float), Shape{cnt, dim}, DataType::F32);
            Tensor exp_tile = im.stage_cast_expand.view(0u, Shape{cnt, 4u, dim}, DataType::F32);
            Tensor dst_tile =
                args.cold_out_rank0->view(row * dim * sizeof(std::uint16_t), Shape{cnt, dim}, DataType::BF16);
            ops::stream_expand(src_tile, exp_tile, &stream);
            ops::stream_mean(exp_tile, dst_tile, &stream);
        }
    }
}

const BaselineColdExpertStats& BaselineColdExpertHook::stats() const noexcept { return impl_->stats; }

}  // namespace amiom::model
