// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/p2p_ar.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "amiom/buffer.hpp"
#include "amiom/error.hpp"
#include "ops/p2p_ar/p2p_ar_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

struct P2pArContext::Impl {
    std::vector<Device*> devices;
    P2pArConfig config{};
    detail::P2pLayout layout{};
    P2pTransport active_transport = P2pTransport::CoherentShm;

    detail::CoherentHostBuffer shm_inbox;
    detail::CoherentHostBuffer shm_flags;

    std::vector<detail::UncachedDeviceBuffer> peer_inboxes;
    std::vector<detail::UncachedDeviceBuffer> peer_flags;

    std::vector<std::shared_ptr<DeviceBuffer>> seq_counters;
    std::vector<detail::UncachedDeviceBuffer> err_flags;
    std::vector<std::uint64_t> timeout_ticks;

    detail::P2pKernelPointers kernel_ptrs{};
};

namespace detail {

struct P2pArContextAccess {
    static P2pArContext::Impl& get(P2pArContext& ctx) noexcept { return *ctx.impl_; }
    static const P2pArContext::Impl& get(const P2pArContext& ctx) noexcept { return *ctx.impl_; }
};

namespace {

[[nodiscard]] bool is_valid_world_size(int world_size) noexcept { return world_size == 2 || world_size == 4; }

[[nodiscard]] bool is_valid_transport(P2pTransport transport) noexcept {
    return transport == P2pTransport::Auto || transport == P2pTransport::CoherentShm ||
           transport == P2pTransport::PeerVramUncached;
}

[[nodiscard]] bool is_f32_or_bf16(DataType dtype) noexcept { return dtype == DataType::F32 || dtype == DataType::BF16; }

[[nodiscard]] bool ranges_overlap(const P2pTensorMeta& lhs, const P2pTensorMeta& rhs) noexcept {
    if (lhs.buffer == nullptr || lhs.buffer != rhs.buffer) {
        return false;
    }
    if (lhs.byte_size == 0u || rhs.byte_size == 0u) {
        return false;
    }
    if (lhs.byte_offset < rhs.byte_offset) {
        return lhs.byte_size > rhs.byte_offset - lhs.byte_offset;
    }
    return rhs.byte_size > lhs.byte_offset - rhs.byte_offset;
}

[[nodiscard]] bool is_exact_same_range(const P2pTensorMeta& lhs, const P2pTensorMeta& rhs) noexcept {
    return lhs.buffer != nullptr && lhs.buffer == rhs.buffer && lhs.byte_offset == rhs.byte_offset &&
           lhs.byte_size == rhs.byte_size;
}

void validate_tensor_initialized(const P2pTensorMeta& meta, const char* op_name, const char* arg_name) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
}

void require_dtype(const P2pTensorMeta& meta, DataType expected, const char* op_name, const char* arg_name) {
    if (meta.dtype != expected) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have dtype " + std::string(dtype_name(expected)) +
            ", got " + std::string(dtype_name(meta.dtype)));
    }
}

void require_same_device(
    const P2pTensorMeta& meta, const void* expected_device, const char* op_name, const char* arg_name) {
    if (meta.device != expected_device) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must reside on the device registered for rank");
    }
}

void require_shape(const P2pTensorMeta& meta, const Shape& expected, const char* op_name, const char* arg_name) {
    if (*meta.shape != expected) {
        throw std::invalid_argument(
            std::string(op_name) + ": shape mismatch for " + arg_name + " " + meta.shape->to_string() + " (expected " +
            expected.to_string() + ")");
    }
}

void require_no_overlap(
    const P2pTensorMeta& out,
    const P2pTensorMeta& other,
    const char* op_name,
    const char* out_name,
    const char* other_name) {
    if (ranges_overlap(out, other)) {
        throw std::invalid_argument(std::string(op_name) + ": " + out_name + " must not alias " + other_name);
    }
}

[[nodiscard]] Shape make_shape_with_leading(
    const Shape& src, std::size_t src_trailing_rank, std::initializer_list<std::size_t> new_trailing) {
    const std::size_t leading_rank = src.rank() - src_trailing_rank;
    std::vector<std::size_t> dims;
    dims.reserve(leading_rank + new_trailing.size());
    for (std::size_t i = 0u; i < leading_rank; ++i) {
        dims.push_back(src[i]);
    }
    for (const std::size_t d : new_trailing) {
        dims.push_back(d);
    }
    return Shape(std::move(dims));
}

[[nodiscard]] std::size_t compute_leading_rows(const Shape& shape, const char* op_name) {
    const std::size_t leading_rank = shape.rank() - 1u;
    for (std::size_t i = 0u; i < leading_rank; ++i) {
        if (shape[i] == 0u) {
            return 0u;
        }
    }
    std::size_t rows = 1u;
    for (std::size_t i = 0u; i < leading_rank; ++i) {
        const std::size_t dim = shape[i];
        if (rows > std::numeric_limits<std::size_t>::max() / dim) {
            throw std::invalid_argument(
                std::string(op_name) + ": leading dimensions overflow row count for shape " + shape.to_string());
        }
        rows *= dim;
    }
    return rows;
}

void validate_rank_and_stream(
    int world_size, int rank, const void* rank_device, const void* stream_device, const char* op_name) {
    if (!is_valid_world_size(world_size)) {
        throw std::invalid_argument(
            std::string(op_name) + ": world_size must be 2 or 4, got " + std::to_string(world_size));
    }
    if (rank < 0 || rank >= world_size) {
        throw std::invalid_argument(
            std::string(op_name) + ": rank " + std::to_string(rank) + " out of range [0, " +
            std::to_string(world_size) + ")");
    }
    if (rank_device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": rank device must not be null");
    }
    if (stream_device != nullptr && stream_device != rank_device) {
        throw std::invalid_argument(std::string(op_name) + ": stream must belong to the device registered for rank");
    }
}

[[nodiscard]] std::size_t compute_payload_bytes(
    std::size_t rows, std::size_t width, std::size_t max_payload_bytes, const char* op_name, std::size_t& numel_out) {
    if (rows == 0u) {
        numel_out = 0u;
        return 0u;
    }
    if (rows > std::numeric_limits<std::size_t>::max() / width) {
        throw std::invalid_argument(std::string(op_name) + ": element count overflows size_t");
    }
    const std::size_t numel = rows * width;
    if (numel > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
        throw std::invalid_argument(std::string(op_name) + ": payload byte size overflows size_t");
    }
    const std::size_t payload_bytes = numel * sizeof(std::uint16_t);
    if (payload_bytes > max_payload_bytes) {
        throw std::invalid_argument(
            std::string(op_name) + ": payload size " + std::to_string(payload_bytes) +
            " B exceeds context max_payload_bytes (" + std::to_string(max_payload_bytes) + " B)");
    }
    numel_out = numel;
    return payload_bytes;
}

}  // namespace

void validate_p2p_context_config(std::span<const P2pDeviceDesc> devices, const P2pArConfig& cfg) {
    const int world_size = static_cast<int>(devices.size());
    if (!is_valid_world_size(world_size)) {
        throw std::invalid_argument("P2pArContext: world_size must be 2 or 4, got " + std::to_string(devices.size()));
    }
    if (!is_valid_transport(cfg.transport)) {
        throw std::invalid_argument("P2pArContext: invalid P2pTransport value");
    }
    if (cfg.max_payload_bytes == 0u) {
        throw std::invalid_argument("P2pArContext: max_payload_bytes must be >= 1");
    }
    if (cfg.timeout_ms == 0u) {
        throw std::invalid_argument("P2pArContext: timeout_ms must be >= 1");
    }

    for (std::size_t i = 0u; i < devices.size(); ++i) {
        if (devices[i].device == nullptr) {
            throw std::invalid_argument("P2pArContext: device pointer at rank " + std::to_string(i) + " is null");
        }
        if (devices[i].ordinal < 0) {
            throw std::invalid_argument("P2pArContext: device ordinal at rank " + std::to_string(i) + " must be >= 0");
        }
        for (std::size_t j = 0u; j < i; ++j) {
            if (devices[i].device == devices[j].device) {
                throw std::invalid_argument("P2pArContext: devices must be distinct Device* instances");
            }
            if (devices[i].ordinal == devices[j].ordinal) {
                throw std::invalid_argument(
                    "P2pArContext: devices must have distinct ordinals (duplicate ordinal " +
                    std::to_string(devices[i].ordinal) + ")");
            }
        }
    }

    // Verify buffer layout does not overflow size_t.
    (void)compute_p2p_layout(world_size, cfg.max_payload_bytes);
}

P2pTransport select_p2p_transport(P2pTransport requested, int world_size, std::span<const int> peer_matrix) {
    if (!is_valid_world_size(world_size)) {
        throw std::invalid_argument(
            "select_p2p_transport: world_size must be 2 or 4, got " + std::to_string(world_size));
    }
    if (!is_valid_transport(requested)) {
        throw std::invalid_argument("select_p2p_transport: invalid P2pTransport value");
    }
    const auto expected_len = static_cast<std::size_t>(world_size) * static_cast<std::size_t>(world_size);
    if (peer_matrix.size() != expected_len) {
        throw std::invalid_argument(
            "select_p2p_transport: peer_matrix size " + std::to_string(peer_matrix.size()) + " must equal " +
            std::to_string(expected_len));
    }

    bool all_peer = true;
    for (int i = 0; i < world_size; ++i) {
        for (int j = 0; j < world_size; ++j) {
            if (i == j) {
                continue;
            }
            const std::size_t idx =
                static_cast<std::size_t>(i) * static_cast<std::size_t>(world_size) + static_cast<std::size_t>(j);
            if (peer_matrix[idx] == 0) {
                all_peer = false;
            }
        }
    }

    if (requested == P2pTransport::CoherentShm) {
        return P2pTransport::CoherentShm;
    }
    if (requested == P2pTransport::PeerVramUncached) {
        if (!all_peer) {
            throw std::runtime_error(
                "P2pArContext: P2pTransport::PeerVramUncached requested, but hipDeviceCanAccessPeer == 0 for one or "
                "more participating GPU pairs (ReBAR / Large BAR may be disabled)");
        }
        return P2pTransport::PeerVramUncached;
    }
    return all_peer ? P2pTransport::PeerVramUncached : P2pTransport::CoherentShm;
}

P2pLayout compute_p2p_layout(int world_size, std::size_t max_payload_bytes) {
    if (!is_valid_world_size(world_size)) {
        throw std::invalid_argument("compute_p2p_layout: world_size must be 2 or 4, got " + std::to_string(world_size));
    }
    if (max_payload_bytes == 0u) {
        throw std::invalid_argument("compute_p2p_layout: max_payload_bytes must be >= 1");
    }
    if (max_payload_bytes > std::numeric_limits<std::size_t>::max() - (kP2pSlotAlignBytes - 1u)) {
        throw std::invalid_argument("compute_p2p_layout: max_payload_bytes overflows alignment rounding");
    }
    const std::size_t slot_stride_bytes =
        ((max_payload_bytes + kP2pSlotAlignBytes - 1u) / kP2pSlotAlignBytes) * kP2pSlotAlignBytes;
    const std::size_t total_slots = static_cast<std::size_t>(kP2pSlots) * static_cast<std::size_t>(world_size);
    if (slot_stride_bytes > std::numeric_limits<std::size_t>::max() / total_slots) {
        throw std::invalid_argument("compute_p2p_layout: inbox byte size overflows size_t");
    }
    const std::size_t inbox_bytes = slot_stride_bytes * total_slots;
    const std::size_t flags_u64_count = static_cast<std::size_t>(kP2pMaxBlocks) * static_cast<std::size_t>(world_size) *
                                        static_cast<std::size_t>(kP2pFlagStrideU64);
    return P2pLayout{
        .world_size = world_size,
        .max_payload_bytes = max_payload_bytes,
        .slot_stride_bytes = slot_stride_bytes,
        .slot_stride_u16 = slot_stride_bytes / sizeof(std::uint16_t),
        .slot_stride_vec4 = slot_stride_bytes / kP2pVecAlignBytes,
        .inbox_bytes = inbox_bytes,
        .flags_u64_count = flags_u64_count,
        .flags_bytes = flags_u64_count * sizeof(std::uint64_t),
    };
}

std::uint32_t compute_ar_grid_blocks(std::size_t payload_bytes) noexcept {
    if (payload_bytes == 0u) {
        return 0u;
    }
    if (payload_bytes < kP2pSmallGridCutoffBytes) {
        return 1u;
    }
    if (payload_bytes <= kP2pMediumGridCutoffBytes) {
        return 4u;
    }
    const std::size_t blocks = (payload_bytes - 1u) / kP2pSmallGridCutoffBytes + 1u;
    return static_cast<std::uint32_t>(std::min<std::size_t>(blocks, kP2pMaxBlocks));
}

std::uint32_t compute_fused_grid_blocks(std::size_t rows, std::size_t payload_bytes) noexcept {
    if (rows == 0u || payload_bytes == 0u) {
        return 0u;
    }
    const std::uint32_t base = compute_ar_grid_blocks(payload_bytes);
    return static_cast<std::uint32_t>(std::min<std::size_t>(rows, base));
}

P2pDims validate_p2p_ar_inputs(
    int world_size,
    int rank,
    const void* rank_device,
    std::size_t max_payload_bytes,
    const P2pTensorMeta& src,
    const P2pTensorMeta& dst,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::p2p_allreduce";
    validate_rank_and_stream(world_size, rank, rank_device, stream_device, kOp);

    validate_tensor_initialized(src, kOp, "src");
    validate_tensor_initialized(dst, kOp, "dst");
    require_dtype(src, DataType::BF16, kOp, "src");
    require_dtype(dst, DataType::BF16, kOp, "dst");
    require_same_device(src, rank_device, kOp, "src");
    require_same_device(dst, rank_device, kOp, "dst");

    if (src.shape->rank() < 1u) {
        throw std::invalid_argument(std::string(kOp) + ": src must have rank >= 1, got " + src.shape->to_string());
    }
    const std::size_t width = (*src.shape)[src.shape->rank() - 1u];
    if (width == 0u) {
        throw std::invalid_argument(
            std::string(kOp) + ": src last dimension (width) must be >= 1, got " + src.shape->to_string());
    }
    require_shape(dst, *src.shape, kOp, "dst");

    const std::size_t rows = compute_leading_rows(*src.shape, kOp);
    std::size_t numel = 0u;
    const std::size_t payload_bytes = compute_payload_bytes(rows, width, max_payload_bytes, kOp, numel);

    if (ranges_overlap(dst, src) && !is_exact_same_range(dst, src)) {
        throw std::invalid_argument(
            std::string(kOp) + ": dst may alias src only when pointing to the exact same byte range");
    }

    return P2pDims{
        .rows = rows,
        .width = width,
        .numel = numel,
        .payload_bytes = payload_bytes,
    };
}

P2pDims validate_p2p_fused_inputs(
    int world_size,
    int rank,
    const void* rank_device,
    std::size_t max_payload_bytes,
    const P2pTensorMeta& src,
    const P2pTensorMeta& residual,
    const P2pTensorMeta& post,
    const P2pTensorMeta& comb,
    const P2pTensorMeta& pre,
    const P2pTensorMeta& norm_weight,
    const P2pTensorMeta& streams_out,
    const P2pTensorMeta& norm_out,
    float eps,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::p2p_allreduce_mhc_rmsnorm";
    validate_rank_and_stream(world_size, rank, rank_device, stream_device, kOp);

    if (!std::isfinite(eps) || eps < 0.0f) {
        throw std::invalid_argument(std::string(kOp) + ": eps must be finite and >= 0");
    }

    validate_tensor_initialized(src, kOp, "src");
    validate_tensor_initialized(residual, kOp, "residual");
    validate_tensor_initialized(post, kOp, "post");
    validate_tensor_initialized(comb, kOp, "comb");
    validate_tensor_initialized(pre, kOp, "pre");
    validate_tensor_initialized(norm_weight, kOp, "norm_weight");
    validate_tensor_initialized(streams_out, kOp, "streams_out");
    validate_tensor_initialized(norm_out, kOp, "norm_out");

    require_dtype(src, DataType::BF16, kOp, "src");
    require_dtype(residual, DataType::F32, kOp, "residual");
    require_dtype(post, DataType::F32, kOp, "post");
    require_dtype(comb, DataType::F32, kOp, "comb");
    require_dtype(pre, DataType::F32, kOp, "pre");
    require_dtype(streams_out, DataType::F32, kOp, "streams_out");
    if (!is_f32_or_bf16(norm_weight.dtype)) {
        throw std::invalid_argument(
            std::string(kOp) + ": norm_weight must have dtype F32 or BF16, got " +
            std::string(dtype_name(norm_weight.dtype)));
    }
    if (!is_f32_or_bf16(norm_out.dtype)) {
        throw std::invalid_argument(
            std::string(kOp) + ": norm_out must have dtype F32 or BF16, got " +
            std::string(dtype_name(norm_out.dtype)));
    }

    require_same_device(src, rank_device, kOp, "src");
    require_same_device(residual, rank_device, kOp, "residual");
    require_same_device(post, rank_device, kOp, "post");
    require_same_device(comb, rank_device, kOp, "comb");
    require_same_device(pre, rank_device, kOp, "pre");
    require_same_device(norm_weight, rank_device, kOp, "norm_weight");
    require_same_device(streams_out, rank_device, kOp, "streams_out");
    require_same_device(norm_out, rank_device, kOp, "norm_out");

    if (src.shape->rank() < 1u) {
        throw std::invalid_argument(std::string(kOp) + ": src must have rank >= 1, got " + src.shape->to_string());
    }
    const std::size_t width = (*src.shape)[src.shape->rank() - 1u];
    if (width == 0u) {
        throw std::invalid_argument(
            std::string(kOp) + ": src last dimension (width) must be >= 1, got " + src.shape->to_string());
    }

    const Shape expected_res = make_shape_with_leading(*src.shape, 1u, {kP2pHcMult, width});
    const Shape expected_vec4 = make_shape_with_leading(*src.shape, 1u, {kP2pHcMult});
    const Shape expected_comb = make_shape_with_leading(*src.shape, 1u, {kP2pHcMult, kP2pHcMult});
    const Shape expected_weight{width};

    require_shape(residual, expected_res, kOp, "residual");
    require_shape(post, expected_vec4, kOp, "post");
    require_shape(comb, expected_comb, kOp, "comb");
    require_shape(pre, expected_vec4, kOp, "pre");
    require_shape(norm_weight, expected_weight, kOp, "norm_weight");
    require_shape(streams_out, expected_res, kOp, "streams_out");
    require_shape(norm_out, *src.shape, kOp, "norm_out");

    const std::size_t rows = compute_leading_rows(*src.shape, kOp);
    std::size_t numel = 0u;
    const std::size_t payload_bytes = compute_payload_bytes(rows, width, max_payload_bytes, kOp, numel);

    require_no_overlap(streams_out, norm_out, kOp, "streams_out", "norm_out");
    require_no_overlap(streams_out, src, kOp, "streams_out", "src");
    require_no_overlap(streams_out, post, kOp, "streams_out", "post");
    require_no_overlap(streams_out, comb, kOp, "streams_out", "comb");
    require_no_overlap(streams_out, pre, kOp, "streams_out", "pre");
    require_no_overlap(streams_out, norm_weight, kOp, "streams_out", "norm_weight");
    if (ranges_overlap(streams_out, residual) && !is_exact_same_range(streams_out, residual)) {
        throw std::invalid_argument(
            std::string(kOp) + ": streams_out may alias residual only at the exact same byte range");
    }

    require_no_overlap(norm_out, residual, kOp, "norm_out", "residual");
    require_no_overlap(norm_out, post, kOp, "norm_out", "post");
    require_no_overlap(norm_out, comb, kOp, "norm_out", "comb");
    require_no_overlap(norm_out, pre, kOp, "norm_out", "pre");
    require_no_overlap(norm_out, norm_weight, kOp, "norm_out", "norm_weight");
    if (ranges_overlap(norm_out, src) && (!is_exact_same_range(norm_out, src) || norm_out.dtype != DataType::BF16)) {
        throw std::invalid_argument(
            std::string(kOp) + ": norm_out may alias src only at identical byte range with BF16 dtype");
    }

    return P2pDims{
        .rows = rows,
        .width = width,
        .numel = numel,
        .payload_bytes = payload_bytes,
    };
}

CoherentHostBuffer::CoherentHostBuffer(std::size_t bytes) {
    if (bytes == 0u) {
        throw std::invalid_argument("CoherentHostBuffer: allocation size must be >= 1");
    }
    void* ptr = nullptr;
    AMIOM_HIP_CHECK(hipHostMalloc(&ptr, bytes, hipHostMallocCoherent | hipHostMallocMapped));
    data_ = ptr;
    size_bytes_ = bytes;
}

CoherentHostBuffer::~CoherentHostBuffer() noexcept { release(); }

CoherentHostBuffer::CoherentHostBuffer(CoherentHostBuffer&& other) noexcept :
    data_(other.data_), size_bytes_(other.size_bytes_) {
    other.data_ = nullptr;
    other.size_bytes_ = 0u;
}

CoherentHostBuffer& CoherentHostBuffer::operator=(CoherentHostBuffer&& other) noexcept {
    if (this != &other) {
        release();
        data_ = other.data_;
        size_bytes_ = other.size_bytes_;
        other.data_ = nullptr;
        other.size_bytes_ = 0u;
    }
    return *this;
}

void CoherentHostBuffer::zero() {
    if (data_ != nullptr && size_bytes_ > 0u) {
        std::memset(data_, 0, size_bytes_);
    }
}

void CoherentHostBuffer::release() noexcept {
    if (data_ != nullptr) {
        (void)hipHostFree(data_);
        data_ = nullptr;
    }
    size_bytes_ = 0u;
}

UncachedDeviceBuffer::UncachedDeviceBuffer(int device_ordinal, std::size_t bytes) {
    if (device_ordinal < 0) {
        throw std::invalid_argument("UncachedDeviceBuffer: device_ordinal must be >= 0");
    }
    if (bytes == 0u) {
        throw std::invalid_argument("UncachedDeviceBuffer: allocation size must be >= 1");
    }
    amiom::detail::ScopedDevice guard(device_ordinal);
    void* ptr = nullptr;
    AMIOM_HIP_CHECK(hipExtMallocWithFlags(&ptr, bytes, hipDeviceMallocUncached));
    device_ordinal_ = device_ordinal;
    data_ = ptr;
    size_bytes_ = bytes;
}

UncachedDeviceBuffer::~UncachedDeviceBuffer() noexcept { release(); }

UncachedDeviceBuffer::UncachedDeviceBuffer(UncachedDeviceBuffer&& other) noexcept :
    device_ordinal_(other.device_ordinal_), data_(other.data_), size_bytes_(other.size_bytes_) {
    other.device_ordinal_ = -1;
    other.data_ = nullptr;
    other.size_bytes_ = 0u;
}

UncachedDeviceBuffer& UncachedDeviceBuffer::operator=(UncachedDeviceBuffer&& other) noexcept {
    if (this != &other) {
        release();
        device_ordinal_ = other.device_ordinal_;
        data_ = other.data_;
        size_bytes_ = other.size_bytes_;
        other.device_ordinal_ = -1;
        other.data_ = nullptr;
        other.size_bytes_ = 0u;
    }
    return *this;
}

void UncachedDeviceBuffer::zero() {
    if (data_ != nullptr && size_bytes_ > 0u) {
        amiom::detail::ScopedDevice guard(device_ordinal_);
        AMIOM_HIP_CHECK(hipMemset(data_, 0, size_bytes_));
    }
}

void UncachedDeviceBuffer::release() noexcept {
    if (data_ != nullptr) {
        amiom::detail::ScopedDeviceNoThrow guard(device_ordinal_);
        (void)hipFree(data_);
        data_ = nullptr;
    }
    device_ordinal_ = -1;
    size_bytes_ = 0u;
}

std::uint32_t read_p2p_error_flag(const P2pArContext& ctx, int rank) {
    const auto& impl = P2pArContextAccess::get(ctx);
    const int world_size = static_cast<int>(impl.devices.size());
    if (rank < 0 || rank >= world_size) {
        throw std::invalid_argument("read_p2p_error_flag: rank out of range");
    }
    const auto r = static_cast<std::size_t>(rank);
    amiom::detail::ScopedDevice guard(impl.devices[r]->ordinal());
    std::uint32_t err = 0u;
    AMIOM_HIP_CHECK(hipMemcpy(&err, impl.err_flags[r].data(), sizeof(err), hipMemcpyDeviceToHost));
    return err;
}

}  // namespace detail

P2pArContext::P2pArContext(std::vector<Device*> devices, P2pArConfig cfg) : impl_(std::make_unique<Impl>()) {
    std::vector<detail::P2pDeviceDesc> descs;
    descs.reserve(devices.size());
    for (Device* dev : devices) {
        descs.push_back(
            detail::P2pDeviceDesc{
                .device = static_cast<const void*>(dev),
                .ordinal = (dev != nullptr) ? dev->ordinal() : -1,
            });
    }
    detail::validate_p2p_context_config(descs, cfg);

    const int world_size = static_cast<int>(devices.size());
    const auto ws_sz = static_cast<std::size_t>(world_size);

    std::vector<int> peer_matrix(ws_sz * ws_sz, 0);
    for (int i = 0; i < world_size; ++i) {
        for (int j = 0; j < world_size; ++j) {
            if (i == j) {
                continue;
            }
            int can_access = 0;
            AMIOM_HIP_CHECK(hipDeviceCanAccessPeer(
                &can_access,
                devices[static_cast<std::size_t>(i)]->ordinal(),
                devices[static_cast<std::size_t>(j)]->ordinal()));
            peer_matrix[static_cast<std::size_t>(i) * ws_sz + static_cast<std::size_t>(j)] = can_access;
        }
    }

    const P2pTransport active = detail::select_p2p_transport(cfg.transport, world_size, peer_matrix);
    const detail::P2pLayout layout = detail::compute_p2p_layout(world_size, cfg.max_payload_bytes);

    impl_->devices = std::move(devices);
    impl_->config = cfg;
    impl_->layout = layout;
    impl_->active_transport = active;

    impl_->seq_counters.reserve(ws_sz);
    impl_->err_flags.reserve(ws_sz);
    impl_->timeout_ticks.reserve(ws_sz);

    constexpr int kFallbackWallClockRateKhz = 100000;  // 100 MHz
    for (std::size_t r = 0u; r < ws_sz; ++r) {
        Device& dev = *impl_->devices[r];
        impl_->seq_counters.push_back(
            DeviceBuffer::allocate(dev, static_cast<std::size_t>(detail::kP2pMaxBlocks) * sizeof(std::uint64_t)));
        impl_->err_flags.emplace_back(
            dev.ordinal(), static_cast<std::size_t>(detail::kP2pFlagStrideU64) * sizeof(std::uint64_t));

        int rate_khz = 0;
        const hipError_t attr_err = hipDeviceGetAttribute(&rate_khz, hipDeviceAttributeWallClockRate, dev.ordinal());
        if (attr_err != hipSuccess) {
            (void)hipGetLastError();
            rate_khz = kFallbackWallClockRateKhz;
        } else if (rate_khz <= 0) {
            rate_khz = kFallbackWallClockRateKhz;
        }
        impl_->timeout_ticks.push_back(
            static_cast<std::uint64_t>(cfg.timeout_ms) * static_cast<std::uint64_t>(rate_khz));
    }

    if (active == P2pTransport::CoherentShm) {
        amiom::detail::ScopedDevice guard(impl_->devices[0]->ordinal());
        impl_->shm_inbox = detail::CoherentHostBuffer(layout.inbox_bytes);
        impl_->shm_flags = detail::CoherentHostBuffer(layout.flags_bytes);
        impl_->shm_inbox.zero();
        impl_->kernel_ptrs.inbox[0] = impl_->shm_inbox.data();
        impl_->kernel_ptrs.flags[0] = static_cast<std::uint64_t*>(impl_->shm_flags.data());
    } else {
        for (std::size_t i = 0u; i < ws_sz; ++i) {
            for (std::size_t j = 0u; j < ws_sz; ++j) {
                if (i == j) {
                    continue;
                }
                if (!impl_->devices[i]->enable_peer_access(*impl_->devices[j])) {
                    throw std::runtime_error(
                        "P2pArContext: Device::enable_peer_access failed between ordinals " +
                        std::to_string(impl_->devices[i]->ordinal()) + " and " +
                        std::to_string(impl_->devices[j]->ordinal()));
                }
            }
        }
        impl_->peer_inboxes.reserve(ws_sz);
        impl_->peer_flags.reserve(ws_sz);
        for (std::size_t r = 0u; r < ws_sz; ++r) {
            const int ord = impl_->devices[r]->ordinal();
            impl_->peer_inboxes.emplace_back(ord, layout.inbox_bytes);
            impl_->peer_flags.emplace_back(ord, layout.flags_bytes);
            impl_->peer_inboxes[r].zero();
            impl_->kernel_ptrs.inbox[r] = impl_->peer_inboxes[r].data();
            impl_->kernel_ptrs.flags[r] = static_cast<std::uint64_t*>(impl_->peer_flags[r].data());
        }
    }

    reset_sequence();
}

P2pArContext::~P2pArContext() noexcept = default;

int P2pArContext::world_size() const noexcept { return static_cast<int>(impl_->devices.size()); }

P2pTransport P2pArContext::active_transport() const noexcept { return impl_->active_transport; }

std::size_t P2pArContext::max_payload_bytes() const noexcept { return impl_->layout.max_payload_bytes; }

void P2pArContext::reset_sequence() {
    for (Device* dev : impl_->devices) {
        dev->synchronize();
    }

    const std::size_t ws_sz = impl_->devices.size();
    for (std::size_t r = 0u; r < ws_sz; ++r) {
        amiom::detail::ScopedDevice guard(impl_->devices[r]->ordinal());
        AMIOM_HIP_CHECK(hipMemset(impl_->seq_counters[r]->data(), 0, impl_->seq_counters[r]->size_bytes()));
        impl_->err_flags[r].zero();
    }

    if (impl_->active_transport == P2pTransport::CoherentShm) {
        impl_->shm_flags.zero();
    } else {
        for (std::size_t r = 0u; r < ws_sz; ++r) {
            impl_->peer_flags[r].zero();
        }
    }

    for (Device* dev : impl_->devices) {
        dev->synchronize();
    }
}

namespace {

[[nodiscard]] detail::P2pTensorMeta make_tensor_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::P2pTensorMeta{
        .has_buffer = has_buf,
        .buffer = buf.get(),
        .byte_offset = tensor.byte_offset(),
        .byte_size = tensor.byte_size(),
        .shape = &tensor.shape(),
        .dtype = tensor.dtype(),
        .layout = tensor.layout(),
        .device = has_buf ? static_cast<const void*>(&tensor.device()) : nullptr,
    };
}

[[nodiscard]] const void* stream_device_ptr(const Stream* stream) noexcept {
    return (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
}

}  // namespace

void p2p_allreduce(P2pArContext& ctx, int rank, const Tensor& src, Tensor& dst, Stream* stream) {
    auto& impl = detail::P2pArContextAccess::get(ctx);
    const int world_size = static_cast<int>(impl.devices.size());
    const void* rank_device = (rank >= 0 && rank < world_size)
                                  ? static_cast<const void*>(impl.devices[static_cast<std::size_t>(rank)])
                                  : nullptr;

    const detail::P2pDims dims = detail::validate_p2p_ar_inputs(
        world_size,
        rank,
        rank_device,
        impl.layout.max_payload_bytes,
        make_tensor_meta(src),
        make_tensor_meta(dst),
        stream_device_ptr(stream));
    if (dims.rows == 0u || dims.numel == 0u) {
        return;
    }

    const auto r = static_cast<std::size_t>(rank);
    Device& dev = *impl.devices[r];
    Stream& target_stream = (stream != nullptr) ? *stream : dev.compute_stream();

    amiom::detail::ScopedDevice guard(dev.ordinal());
    detail::launch_p2p_allreduce_kernel(
        detail::P2pArLaunchArgs{
            .world_size = world_size,
            .is_peer_vram = (impl.active_transport == P2pTransport::PeerVramUncached),
            .rank = rank,
            .src = src.data_as<const std::uint16_t>(),
            .dst = dst.data_as<std::uint16_t>(),
            .ptrs = impl.kernel_ptrs,
            .numel = dims.numel,
            .slot_stride_u16 = impl.layout.slot_stride_u16,
            .seq_counter = reinterpret_cast<std::uint64_t*>(impl.seq_counters[r]->data()),
            .err_flag = static_cast<std::uint32_t*>(impl.err_flags[r].data()),
            .timeout_ticks = impl.timeout_ticks[r],
            .nblocks = detail::compute_ar_grid_blocks(dims.payload_bytes),
            .stream = target_stream.raw(),
        });
}

void p2p_allreduce_mhc_rmsnorm(
    P2pArContext& ctx,
    int rank,
    const Tensor& src,
    const Tensor& residual,
    const Tensor& post,
    const Tensor& comb,
    const Tensor& pre,
    const Tensor& norm_weight,
    Tensor& streams_out,
    Tensor& norm_out,
    float eps,
    Stream* stream) {
    auto& impl = detail::P2pArContextAccess::get(ctx);
    const int world_size = static_cast<int>(impl.devices.size());
    const void* rank_device = (rank >= 0 && rank < world_size)
                                  ? static_cast<const void*>(impl.devices[static_cast<std::size_t>(rank)])
                                  : nullptr;

    const detail::P2pDims dims = detail::validate_p2p_fused_inputs(
        world_size,
        rank,
        rank_device,
        impl.layout.max_payload_bytes,
        make_tensor_meta(src),
        make_tensor_meta(residual),
        make_tensor_meta(post),
        make_tensor_meta(comb),
        make_tensor_meta(pre),
        make_tensor_meta(norm_weight),
        make_tensor_meta(streams_out),
        make_tensor_meta(norm_out),
        eps,
        stream_device_ptr(stream));
    if (dims.rows == 0u || dims.numel == 0u) {
        return;
    }

    const auto r = static_cast<std::size_t>(rank);
    Device& dev = *impl.devices[r];
    Stream& target_stream = (stream != nullptr) ? *stream : dev.compute_stream();

    amiom::detail::ScopedDevice guard(dev.ordinal());
    detail::launch_p2p_allreduce_mhc_rmsnorm_kernel(
        detail::P2pFusedLaunchArgs{
            .world_size = world_size,
            .is_peer_vram = (impl.active_transport == P2pTransport::PeerVramUncached),
            .rank = rank,
            .src = src.data_as<const std::uint16_t>(),
            .residual = residual.data_as<const float>(),
            .post = post.data_as<const float>(),
            .comb = comb.data_as<const float>(),
            .pre = pre.data_as<const float>(),
            .norm_weight = norm_weight.data(),
            .norm_weight_dtype = norm_weight.dtype(),
            .streams_out = streams_out.data_as<float>(),
            .norm_out = norm_out.data(),
            .norm_out_dtype = norm_out.dtype(),
            .ptrs = impl.kernel_ptrs,
            .rows = dims.rows,
            .width = dims.width,
            .slot_stride_u16 = impl.layout.slot_stride_u16,
            .eps = eps,
            .seq_counter = reinterpret_cast<std::uint64_t*>(impl.seq_counters[r]->data()),
            .err_flag = static_cast<std::uint32_t*>(impl.err_flags[r].data()),
            .timeout_ticks = impl.timeout_ticks[r],
            .nblocks = detail::compute_fused_grid_blocks(dims.rows, dims.payload_bytes),
            .stream = target_stream.raw(),
        });
}

}  // namespace amiom::ops
