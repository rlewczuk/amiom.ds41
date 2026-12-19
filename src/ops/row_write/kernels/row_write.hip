// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "amiom/error.hpp"
#include "ops/row_write/row_write_detail.hpp"

namespace amiom::ops::detail {

namespace {

// Local gfx1201 helpers (zero sibling op dependencies).
#define R4D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

#ifdef __HIP_DEVICE_COMPILE__
#define RW_GLOBAL __attribute__((address_space(1)))
#define RW_CONST __attribute__((address_space(4)))
#else
#define RW_GLOBAL
#define RW_CONST
#endif

template <class T>
__device__ __forceinline__ const RW_GLOBAL T* as_global(const T* p) {
    return (const RW_GLOBAL T*)p;
}

template <class T>
__device__ __forceinline__ RW_GLOBAL T* as_global_mut(T* p) {
    return (RW_GLOBAL T*)p;
}

template <class T>
const __device__ __forceinline__ RW_CONST T* uniform_const(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    const auto u = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
    const auto lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const auto hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32u)));
    const auto* up =
        reinterpret_cast<const T*>(static_cast<std::uintptr_t>((static_cast<std::uint64_t>(hi) << 32u) | lo));
    return (const RW_CONST T*)up;
#else
    return (const RW_CONST T*)p;
#endif
}

template <class Unit>
__global__ __launch_bounds__(kRowWriteMaxBlockThreads) R4D_WAVES(8) void row_write_kernel(
    const Unit* __restrict__ src,
    const std::int32_t* __restrict__ row_ids,
    Unit* __restrict__ dst,
    std::uint64_t src_rows,
    std::uint64_t dst_rows,
    std::uint64_t units_per_row,
    std::uint64_t row_offset) {
    const std::uint64_t x0 = static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
                             static_cast<std::uint64_t>(threadIdx.x);
    if (x0 >= units_per_row) {
        return;
    }

    const std::uint64_t x_stride = static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
    const RW_CONST std::int32_t* ids_const = uniform_const(row_ids);
    const RW_GLOBAL Unit* src_g = as_global(src);
    RW_GLOBAL Unit* dst_g = as_global_mut(dst);

    for (std::uint64_t r = static_cast<std::uint64_t>(blockIdx.y); r < src_rows;
         r += static_cast<std::uint64_t>(gridDim.y)) {
        const std::int32_t id = ids_const[r];
        if (id < 0) {
            continue;
        }
        const std::uint64_t dst_row = static_cast<std::uint64_t>(id) + row_offset;
        if (dst_row >= dst_rows) {
            continue;
        }
        const std::uint64_t src_base = r * units_per_row;
        const std::uint64_t dst_base = dst_row * units_per_row;
        for (std::uint64_t u = x0; u < units_per_row; u += x_stride) {
            dst_g[dst_base + u] = src_g[src_base + u];
        }
    }
}

}  // namespace

void launch_row_write_kernel(
    const void* src,
    const std::int32_t* row_ids,
    void* dst,
    std::size_t src_rows,
    std::size_t dst_rows,
    std::size_t units_per_row,
    std::uint64_t row_offset,
    RowWritePath path,
    RowWriteLaunchConfig config,
    hipStream_t stream) {
    if (config.grid_x == 0u || config.grid_y == 0u || config.block_x == 0u) {
        return;
    }

    const dim3 grid(config.grid_x, config.grid_y, 1u);
    const dim3 block(config.block_x, 1u, 1u);
    const auto r_u64 = static_cast<std::uint64_t>(src_rows);
    const auto t_u64 = static_cast<std::uint64_t>(dst_rows);
    const auto u_u64 = static_cast<std::uint64_t>(units_per_row);

    switch (path) {
        case RowWritePath::Vec16:
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(row_write_kernel<u32x4>),
                grid,
                block,
                0,
                stream,
                static_cast<const u32x4*>(src),
                row_ids,
                static_cast<u32x4*>(dst),
                r_u64,
                t_u64,
                u_u64,
                row_offset);
            break;
        case RowWritePath::Vec4:
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(row_write_kernel<std::uint32_t>),
                grid,
                block,
                0,
                stream,
                static_cast<const std::uint32_t*>(src),
                row_ids,
                static_cast<std::uint32_t*>(dst),
                r_u64,
                t_u64,
                u_u64,
                row_offset);
            break;
        case RowWritePath::Byte1:
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(row_write_kernel<std::uint8_t>),
                grid,
                block,
                0,
                stream,
                static_cast<const std::uint8_t*>(src),
                row_ids,
                static_cast<std::uint8_t*>(dst),
                r_u64,
                t_u64,
                u_u64,
                row_offset);
            break;
        default: throw std::invalid_argument("amiom::ops::row_write: unknown RowWritePath");
    }

    AMIOM_HIP_CHECK(hipGetLastError());
}

}  // namespace amiom::ops::detail
