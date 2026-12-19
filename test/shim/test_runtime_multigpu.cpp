// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/event.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

TEST_CASE("Concurrent Device(0) and Device(1) maintain independent allocations and streams") {
    REQUIRE(amiom::Device::device_count() >= 2);

    amiom::Device dev0(0);
    amiom::Device dev1(1);

    CHECK(dev0.ordinal() == 0);
    CHECK(dev1.ordinal() == 1);
    CHECK(dev0.arch().find("gfx1201") != std::string_view::npos);
    CHECK(dev1.arch().find("gfx1201") != std::string_view::npos);
    CHECK(dev0.allocated_bytes() == 0);
    CHECK(dev1.allocated_bytes() == 0);

    {
        amiom::Tensor t0 = amiom::zeros(amiom::Shape{64}, amiom::DataType::F32, dev0);
        CHECK(dev0.allocated_bytes() == 256);
        CHECK(dev1.allocated_bytes() == 0);

        amiom::Tensor t1 = amiom::zeros(amiom::Shape{128}, amiom::DataType::F32, dev1);
        CHECK(dev0.allocated_bytes() == 256);
        CHECK(dev1.allocated_bytes() == 512);

        // Event::record rejects cross-device stream.
        amiom::Event ev0(dev0);
        CHECK_THROWS_AS(ev0.record(dev1.compute_stream()), std::invalid_argument);
    }

    CHECK(dev0.allocated_bytes() == 0);
    CHECK(dev1.allocated_bytes() == 0);
}

TEST_CASE("Cross-device Event synchronization and copy_peer round-trip between Device(0) and Device(1)") {
    REQUIRE(amiom::Device::device_count() >= 2);

    amiom::Device dev0(0);
    amiom::Device dev1(1);

    constexpr std::size_t kCount = 4096;
    std::vector<std::uint32_t> payload(kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
        payload[i] = static_cast<std::uint32_t>((i + 1u) * 0x9E3779B1u);
    }

    amiom::Tensor t0_src = amiom::create_device_tensor(amiom::Shape{kCount}, amiom::DataType::U32, dev0);
    amiom::Tensor t1_mid = amiom::zeros(amiom::Shape{kCount}, amiom::DataType::U32, dev1);
    amiom::Tensor t0_dst = amiom::zeros(amiom::Shape{kCount}, amiom::DataType::U32, dev0);
    dev0.synchronize();
    dev1.synchronize();

    // H2D on dev0 transfer_stream -> record ev0 -> wait on dev1 compute_stream -> copy_peer(dev0 -> dev1).
    amiom::Event ev0(dev0);
    amiom::copy_to_device(dev0.transfer_stream(), std::as_bytes(std::span<const std::uint32_t>{payload}), t0_src);
    ev0.record(dev0.transfer_stream());

    ev0.wait(dev1.compute_stream());
    amiom::copy_peer(t0_src, t1_mid, dev1.compute_stream());
    dev1.compute_stream().synchronize();

    CHECK(t1_mid.to_vector<std::uint32_t>() == payload);

    // Copy back from dev1 -> dev0 with cross-device Event sync.
    amiom::Event ev1(dev1);
    ev1.record(dev1.compute_stream());
    ev1.wait(dev0.compute_stream());
    amiom::copy_peer(t1_mid, t0_dst, dev0.compute_stream());
    dev0.compute_stream().synchronize();

    CHECK(t0_dst.to_vector<std::uint32_t>() == payload);

    // Same-device copy_peer works too.
    amiom::Tensor t0_clone = amiom::zeros(amiom::Shape{kCount}, amiom::DataType::U32, dev0);
    amiom::copy_peer(t0_dst, t0_clone, dev0.compute_stream());
    dev0.compute_stream().synchronize();
    CHECK(t0_clone.to_vector<std::uint32_t>() == payload);

    // Byte size mismatch throws std::invalid_argument.
    amiom::Tensor t1_small = amiom::zeros(amiom::Shape{16}, amiom::DataType::U32, dev1);
    CHECK_THROWS_AS(amiom::copy_peer(t0_src, t1_small, dev1.compute_stream()), std::invalid_argument);
}
