// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "amiom/dtype.hpp"
#include "amiom/layout.hpp"
#include "amiom/ops/p2p_ar.hpp"
#include "amiom/shape.hpp"

namespace amiom::ops::detail {

inline constexpr std::uint32_t kP2pSlots = 4u;
inline constexpr std::uint32_t kP2pMaxBlocks = 16u;
inline constexpr std::uint32_t kP2pMaxRanks = 4u;
inline constexpr std::uint32_t kP2pFlagStrideU64 = 8u;  // 64 B per flag to eliminate false sharing
inline constexpr std::uint32_t kP2pBlockSize = 256u;    // 8 Wave32 waves on gfx1201
inline constexpr std::size_t kP2pHcMult = 4u;
inline constexpr std::size_t kP2pSlotAlignBytes = 64u;
inline constexpr std::size_t kP2pVecAlignBytes = 16u;
inline constexpr std::size_t kP2pSmallGridCutoffBytes = 16384u;
inline constexpr std::size_t kP2pMediumGridCutoffBytes = 65536u;
inline constexpr std::size_t kP2pFusedLdsCacheMaxDim = 8128u;  // 32,512 B + smem <= 32,768 B LDS

struct P2pDeviceDesc {
    const void* device = nullptr;
    int ordinal = -1;
};

struct P2pTensorMeta {
    bool has_buffer = false;
    const void* buffer = nullptr;
    std::size_t byte_offset = 0;
    std::size_t byte_size = 0;
    const Shape* shape = nullptr;
    DataType dtype = DataType::BF16;
    StorageLayout layout = StorageLayout::RowMajor;
    const void* device = nullptr;
};

struct P2pLayout {
    int world_size = 0;
    std::size_t max_payload_bytes = 0;
    std::size_t slot_stride_bytes = 0;
    std::size_t slot_stride_u16 = 0;
    std::size_t slot_stride_vec4 = 0;
    std::size_t inbox_bytes = 0;
    std::size_t flags_u64_count = 0;
    std::size_t flags_bytes = 0;

    [[nodiscard]] bool operator==(const P2pLayout&) const = default;
};

struct P2pDims {
    std::size_t rows = 0;
    std::size_t width = 0;
    std::size_t numel = 0;
    std::size_t payload_bytes = 0;

    [[nodiscard]] bool operator==(const P2pDims&) const = default;
};

// Pure-host validation, transport selection, stride, and grid-size helpers.
void validate_p2p_context_config(std::span<const P2pDeviceDesc> devices, const P2pArConfig& cfg);

[[nodiscard]] P2pTransport select_p2p_transport(
    P2pTransport requested, int world_size, std::span<const int> peer_matrix);

[[nodiscard]] P2pLayout compute_p2p_layout(int world_size, std::size_t max_payload_bytes);

[[nodiscard]] constexpr std::size_t p2p_slot_rank_byte_offset(
    std::uint32_t slot, int rank, int world_size, std::size_t slot_stride_bytes) noexcept {
    return (static_cast<std::size_t>(slot) * static_cast<std::size_t>(world_size) + static_cast<std::size_t>(rank)) *
           slot_stride_bytes;
}

[[nodiscard]] constexpr std::size_t p2p_flag_u64_offset(std::uint32_t block, int rank, int world_size) noexcept {
    return (static_cast<std::size_t>(block) * static_cast<std::size_t>(world_size) + static_cast<std::size_t>(rank)) *
           static_cast<std::size_t>(kP2pFlagStrideU64);
}

[[nodiscard]] std::uint32_t compute_ar_grid_blocks(std::size_t payload_bytes) noexcept;

[[nodiscard]] std::uint32_t compute_fused_grid_blocks(std::size_t rows, std::size_t payload_bytes) noexcept;

[[nodiscard]] P2pDims validate_p2p_ar_inputs(
    int world_size,
    int rank,
    const void* rank_device,
    std::size_t max_payload_bytes,
    const P2pTensorMeta& src,
    const P2pTensorMeta& dst,
    const void* stream_device);

[[nodiscard]] P2pDims validate_p2p_fused_inputs(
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
    const void* stream_device);

// RAII wrapper for hipHostMalloc(..., hipHostMallocCoherent | hipHostMallocMapped).
class CoherentHostBuffer {
public:
    CoherentHostBuffer() noexcept = default;
    explicit CoherentHostBuffer(std::size_t bytes);
    ~CoherentHostBuffer() noexcept;

    CoherentHostBuffer(const CoherentHostBuffer&) = delete;
    CoherentHostBuffer& operator=(const CoherentHostBuffer&) = delete;
    CoherentHostBuffer(CoherentHostBuffer&& other) noexcept;
    CoherentHostBuffer& operator=(CoherentHostBuffer&& other) noexcept;

    [[nodiscard]] void* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size_bytes() const noexcept { return size_bytes_; }
    void zero();
    void release() noexcept;

private:
    void* data_ = nullptr;
    std::size_t size_bytes_ = 0;
};

// RAII wrapper for hipExtMallocWithFlags(..., hipDeviceMallocUncached) on a specific GPU ordinal.
class UncachedDeviceBuffer {
public:
    UncachedDeviceBuffer() noexcept = default;
    UncachedDeviceBuffer(int device_ordinal, std::size_t bytes);
    ~UncachedDeviceBuffer() noexcept;

    UncachedDeviceBuffer(const UncachedDeviceBuffer&) = delete;
    UncachedDeviceBuffer& operator=(const UncachedDeviceBuffer&) = delete;
    UncachedDeviceBuffer(UncachedDeviceBuffer&& other) noexcept;
    UncachedDeviceBuffer& operator=(UncachedDeviceBuffer&& other) noexcept;

    [[nodiscard]] void* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size_bytes() const noexcept { return size_bytes_; }
    [[nodiscard]] int device_ordinal() const noexcept { return device_ordinal_; }
    void zero();
    void release() noexcept;

private:
    int device_ordinal_ = -1;
    void* data_ = nullptr;
    std::size_t size_bytes_ = 0;
};

// Reads the per-rank device timeout/error flag (0 means no timeout observed).
[[nodiscard]] std::uint32_t read_p2p_error_flag(const P2pArContext& ctx, int rank);

// Kernel pointer table passed by value to HIP kernels.
// For CoherentShm: inbox[0] and flags[0] hold the shared host-coherent buffers.
// For PeerVramUncached: inbox[r] and flags[r] hold rank r's uncached VRAM buffers.
struct P2pKernelPointers {
    std::array<void*, kP2pMaxRanks> inbox{};
    std::array<std::uint64_t*, kP2pMaxRanks> flags{};
};

struct P2pArLaunchArgs {
    int world_size = 0;
    bool is_peer_vram = false;
    int rank = 0;
    const std::uint16_t* src = nullptr;
    std::uint16_t* dst = nullptr;
    P2pKernelPointers ptrs{};
    std::size_t numel = 0;
    std::size_t slot_stride_u16 = 0;
    std::uint64_t* seq_counter = nullptr;
    std::uint32_t* err_flag = nullptr;
    std::uint64_t timeout_ticks = 0;
    std::uint32_t nblocks = 0;
    hipStream_t stream = nullptr;
};

struct P2pFusedLaunchArgs {
    int world_size = 0;
    bool is_peer_vram = false;
    int rank = 0;
    const std::uint16_t* src = nullptr;
    const float* residual = nullptr;
    const float* post = nullptr;
    const float* comb = nullptr;
    const float* pre = nullptr;
    const void* norm_weight = nullptr;
    DataType norm_weight_dtype = DataType::BF16;
    float* streams_out = nullptr;
    void* norm_out = nullptr;
    DataType norm_out_dtype = DataType::BF16;
    P2pKernelPointers ptrs{};
    std::size_t rows = 0;
    std::size_t width = 0;
    std::size_t slot_stride_u16 = 0;
    float eps = kDefaultP2pRmsNormEps;
    std::uint64_t* seq_counter = nullptr;
    std::uint32_t* err_flag = nullptr;
    std::uint64_t timeout_ticks = 0;
    std::uint32_t nblocks = 0;
    hipStream_t stream = nullptr;
};

void launch_p2p_allreduce_kernel(const P2pArLaunchArgs& args);

void launch_p2p_allreduce_mhc_rmsnorm_kernel(const P2pFusedLaunchArgs& args);

}  // namespace amiom::ops::detail
