// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

namespace amiom::ops {

inline constexpr float kDefaultP2pRmsNormEps = 1e-20f;

enum class P2pTransport : std::uint8_t {
    Auto,
    CoherentShm,
    PeerVramUncached,
};

struct P2pArConfig {
    std::size_t max_payload_bytes = 65536;
    P2pTransport transport = P2pTransport::Auto;
    std::uint32_t timeout_ms = 5000;
};

namespace detail {
struct P2pArContextAccess;
}  // namespace detail

// Non-copyable RAII context owning the multi-GPU transport inbox/flags and per-rank
// device-resident sequence counters for lockstep Graph-safe all-reduce collectives.
class P2pArContext {
public:
    explicit P2pArContext(std::vector<Device*> devices, P2pArConfig cfg = {});
    ~P2pArContext() noexcept;

    P2pArContext(const P2pArContext&) = delete;
    P2pArContext& operator=(const P2pArContext&) = delete;
    P2pArContext(P2pArContext&&) = delete;
    P2pArContext& operator=(P2pArContext&&) = delete;

    [[nodiscard]] int world_size() const noexcept;
    [[nodiscard]] P2pTransport active_transport() const noexcept;
    [[nodiscard]] std::size_t max_payload_bytes() const noexcept;
    void reset_sequence();

private:
    struct Impl;
    friend struct detail::P2pArContextAccess;
    std::unique_ptr<Impl> impl_;
};

void p2p_allreduce(P2pArContext& ctx, int rank, const Tensor& src, Tensor& dst, Stream* stream = nullptr);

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
    float eps = kDefaultP2pRmsNormEps,
    Stream* stream = nullptr);

}  // namespace amiom::ops
