// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "amiom/buffer.hpp"
#include "amiom/device.hpp"
#include "amiom/dtype.hpp"
#include "amiom/error.hpp"
#include "amiom/event.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/shape.hpp"
#include "amiom/stream.hpp"
#include "amiom/tensor.hpp"

TEST_CASE("Device queries, streams, synchronize, and invalid ordinal handling") {
    REQUIRE(amiom::Device::device_count() >= 1);

    CHECK_THROWS_AS((void)amiom::Device(-1), std::invalid_argument);
    CHECK_THROWS_AS((void)amiom::Device(amiom::Device::device_count()), std::invalid_argument);

    amiom::Device dev(0);
    CHECK(dev.ordinal() == 0);
    CHECK(!dev.name().empty());
    CHECK(dev.arch().find("gfx1201") != std::string_view::npos);
    CHECK(dev.total_bytes() > 0);
    CHECK(dev.free_bytes() > 0);
    CHECK(dev.free_bytes() <= dev.total_bytes());
    CHECK(dev.allocated_bytes() == 0);

    CHECK(dev.compute_stream().raw() != nullptr);
    CHECK(dev.transfer_stream().raw() != nullptr);
    CHECK(dev.compute_stream().raw() != dev.transfer_stream().raw());
    CHECK(&dev.compute_stream().device() == &dev);
    CHECK(&dev.transfer_stream().device() == &dev);

    CHECK(dev.enable_peer_access(dev));
    CHECK_NOTHROW(dev.synchronize());
}

TEST_CASE("Device::is_large_bar matches hipDeviceAttributeIsLargeBar and is enabled on R9700 hosts") {
    REQUIRE(amiom::Device::device_count() >= 1);

    amiom::Device dev(0);
    int attr_large_bar = -1;
    AMIOM_HIP_CHECK(hipDeviceGetAttribute(&attr_large_bar, hipDeviceAttributeIsLargeBar, 0));

    CHECK(dev.is_large_bar() == (attr_large_bar != 0));
    CHECK(dev.is_large_bar());
}

TEST_CASE("Device lazy hipBLASLt and rocBLAS handles are created once and reused") {
    amiom::Device dev(0);

    hipblasLtHandle_t lt1 = dev.hipblaslt_handle();
    hipblasLtHandle_t lt2 = dev.hipblaslt_handle();
    CHECK(lt1 != nullptr);
    CHECK(lt1 == lt2);

    rocblas_handle rb1 = dev.rocblas_handle();
    rocblas_handle rb2 = dev.rocblas_handle();
    CHECK(rb1 != nullptr);
    CHECK(rb1 == rb2);
}

TEST_CASE("Stream and Event cross-stream synchronization and timing") {
    amiom::Device dev(0);

    // Move semantics for Stream and Event.
    amiom::Stream extra_stream(dev);
    hipStream_t raw_stream = extra_stream.raw();
    REQUIRE(raw_stream != nullptr);
    amiom::Stream moved_stream(std::move(extra_stream));
    CHECK(moved_stream.raw() == raw_stream);
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move) -- verifies moved-from handle is nulled
    CHECK(extra_stream.raw() == nullptr);

    amiom::Event start(dev);
    amiom::Event ready(dev);
    amiom::Event end(dev);
    hipEvent_t raw_end = end.raw();
    amiom::Event moved_end(std::move(end));
    CHECK(moved_end.raw() == raw_end);
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move) -- verifies moved-from handle is nulled
    CHECK(end.raw() == nullptr);

    // Cross-stream sync: H2D on transfer_stream -> Event::record -> compute_stream Event::wait -> D2H.
    constexpr std::size_t kCount = 4096;
    constexpr std::size_t kBytes = kCount * sizeof(std::uint32_t);
    std::vector<std::uint32_t> h_src(kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
        h_src[i] = static_cast<std::uint32_t>(i * 2654435761u);
    }
    std::vector<std::uint32_t> h_dst(kCount, 0);

    void* d_buf = nullptr;
    AMIOM_HIP_CHECK(hipMalloc(&d_buf, kBytes));

    start.record(dev.transfer_stream());
    AMIOM_HIP_CHECK(hipMemcpyAsync(d_buf, h_src.data(), kBytes, hipMemcpyHostToDevice, dev.transfer_stream().raw()));
    ready.record(dev.transfer_stream());

    ready.wait(dev.compute_stream());
    AMIOM_HIP_CHECK(hipMemcpyAsync(h_dst.data(), d_buf, kBytes, hipMemcpyDeviceToHost, dev.compute_stream().raw()));
    moved_end.record(dev.compute_stream());
    moved_end.synchronize();

    const float ms = amiom::Event::elapsed_ms(start, moved_end);
    CHECK(ms >= 0.0f);
    CHECK(h_dst == h_src);

    AMIOM_HIP_CHECK(hipFree(d_buf));
}

TEST_CASE("DeviceBuffer tracks allocated_bytes and supports zero-byte allocation") {
    amiom::Device dev(0);
    const std::size_t baseline = dev.allocated_bytes();
    CHECK(baseline == 0);

    {
        auto empty = amiom::DeviceBuffer::allocate(dev, 0);
        REQUIRE(empty != nullptr);
        CHECK(empty->data() == nullptr);
        CHECK(empty->size_bytes() == 0);
        CHECK(&empty->device() == &dev);
        CHECK(dev.allocated_bytes() == baseline);

        auto buf = amiom::DeviceBuffer::allocate(dev, 1024);
        REQUIRE(buf != nullptr);
        CHECK(buf->data() != nullptr);
        CHECK(buf->size_bytes() == 1024);
        CHECK(dev.allocated_bytes() == baseline + 1024);
    }

    CHECK(dev.allocated_bytes() == baseline);
}

TEST_CASE("Tensor creation, zeros, copy_to_device/copy_to_host, and from_vector/to_vector") {
    amiom::Device dev(0);
    const std::size_t baseline = dev.allocated_bytes();

    // zeros() produces all-zero device memory.
    {
        amiom::Tensor z = amiom::zeros(amiom::Shape{4, 8}, amiom::DataType::F32, dev);
        CHECK(z.shape() == amiom::Shape{4, 8});
        CHECK(z.dtype() == amiom::DataType::F32);
        CHECK(z.layout() == amiom::StorageLayout::RowMajor);
        CHECK(z.numel() == 32);
        CHECK(z.byte_size() == 128);
        CHECK(z.byte_offset() == 0);
        CHECK(dev.allocated_bytes() == baseline + 128);

        const auto host_z = z.to_vector<float>();
        REQUIRE(host_z.size() == 32);
        for (float v : host_z) {
            CHECK(v == 0.0f);
        }
    }
    CHECK(dev.allocated_bytes() == baseline);

    // F32 round-trip via from_vector / to_vector.
    {
        std::vector<float> input(64);
        for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<float>(i) * 0.25f - 4.0f;
        }
        amiom::Tensor t = amiom::Tensor::from_vector<float>(input, amiom::Shape{8, 8}, amiom::DataType::F32, dev);
        const auto output = t.to_vector<float>();
        CHECK(output == input);

        // Size mismatch throws std::invalid_argument.
        CHECK_THROWS_AS(
            (void)amiom::Tensor::from_vector<float>(input, amiom::Shape{4, 8}, amiom::DataType::F32, dev),
            std::invalid_argument);
    }

    // Raw-byte round-trip for block-quantized DataTypes: Q4_K (256 elems -> 144 B) and MXFP4 (32 elems -> 17 B).
    {
        const amiom::Shape q4k_shape{2, 256};
        const std::size_t q4k_bytes = amiom::byte_size(amiom::DataType::Q4_K, q4k_shape);
        REQUIRE(q4k_bytes == 2 * 144);
        std::vector<std::byte> q4k_in(q4k_bytes);
        for (std::size_t i = 0; i < q4k_bytes; ++i) {
            q4k_in[i] = static_cast<std::byte>((i * 37u + 11u) & 0xFFu);
        }
        amiom::Tensor q4k = amiom::Tensor::from_vector<std::byte>(q4k_in, q4k_shape, amiom::DataType::Q4_K, dev);
        CHECK(q4k.byte_size() == q4k_bytes);
        CHECK(q4k.to_vector<std::byte>() == q4k_in);

        const amiom::Shape mxfp4_shape{3, 32};
        const std::size_t mxfp4_bytes = amiom::byte_size(amiom::DataType::MXFP4, mxfp4_shape);
        REQUIRE(mxfp4_bytes == 3 * 17);
        std::vector<std::byte> mxfp4_in(mxfp4_bytes);
        for (std::size_t i = 0; i < mxfp4_bytes; ++i) {
            mxfp4_in[i] = static_cast<std::byte>((i * 53u + 7u) & 0xFFu);
        }
        amiom::Tensor mxfp4 = amiom::create_device_tensor(mxfp4_shape, amiom::DataType::MXFP4, dev);
        amiom::copy_to_device(dev.transfer_stream(), mxfp4_in, mxfp4);
        std::vector<std::byte> mxfp4_out(mxfp4_bytes);
        amiom::copy_to_host(dev.transfer_stream(), mxfp4, mxfp4_out, true);
        CHECK(mxfp4_out == mxfp4_in);
    }

    CHECK(dev.allocated_bytes() == baseline);
}

TEST_CASE("Tensor::view shares DeviceBuffer with zero allocation and validates bounds/alignment") {
    amiom::Device dev(0);
    const std::size_t baseline = dev.allocated_bytes();

    // Parent tensor: 16 floats = 64 bytes, initialized to zero.
    amiom::Tensor parent = amiom::zeros(amiom::Shape{16}, amiom::DataType::F32, dev);
    REQUIRE(parent.buffer().use_count() == 1);
    const std::size_t after_parent = dev.allocated_bytes();
    CHECK(after_parent == baseline + 64);

    // View elements [4..12) at byte offset 16 (8 floats = 32 bytes).
    amiom::Tensor slice = parent.view(16, amiom::Shape{8}, amiom::DataType::F32);
    CHECK(parent.buffer().use_count() == 2);
    CHECK(slice.buffer() == parent.buffer());
    CHECK(slice.byte_offset() == 16);
    CHECK(slice.data() == parent.data() + 16);
    CHECK(dev.allocated_bytes() == after_parent);

    // Write through the view and verify visibility in the parent tensor.
    const std::vector<float> patch{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    amiom::copy_to_device(dev.compute_stream(), std::as_bytes(std::span<const float>{patch}), slice);
    dev.compute_stream().synchronize();

    const auto full = parent.to_vector<float>();
    REQUIRE(full.size() == 16);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(full[i] == 0.0f);
    }
    for (std::size_t i = 0; i < 8; ++i) {
        CHECK(full[4 + i] == patch[i]);
    }
    for (std::size_t i = 12; i < 16; ++i) {
        CHECK(full[i] == 0.0f);
    }

    // Nested view relative to slice: offset 8 bytes inside slice -> offset 24 in parent (elements [6..8)).
    amiom::Tensor nested = slice.view(8, amiom::Shape{2}, amiom::DataType::F32);
    CHECK(nested.byte_offset() == 24);
    CHECK(nested.to_vector<float>() == std::vector<float>{3.0f, 4.0f});

    // Out-of-bounds and misaligned views throw std::invalid_argument.
    CHECK_THROWS_AS((void)parent.view(2, amiom::Shape{4}, amiom::DataType::F32), std::invalid_argument);
    CHECK_THROWS_AS((void)parent.view(48, amiom::Shape{8}, amiom::DataType::F32), std::invalid_argument);
    CHECK_THROWS_AS((void)slice.view(24, amiom::Shape{16}, amiom::DataType::F32), std::invalid_argument);
}

TEST_CASE("Graph capture, zero-alloc replay, replacement, and release") {
    amiom::Device dev(0);
    amiom::Stream& stream = dev.compute_stream();

    constexpr std::size_t kCount = 32;
    amiom::Tensor src = amiom::zeros(amiom::Shape{kCount}, amiom::DataType::F32, dev, &stream);
    amiom::Tensor dst = amiom::zeros(amiom::Shape{kCount}, amiom::DataType::F32, dev, &stream);
    stream.synchronize();

    amiom::Graph graph(dev);
    CHECK_FALSE(graph.is_captured());
    CHECK_FALSE(amiom::Graph::is_capturing(stream));
    CHECK_THROWS_AS(graph.replay(stream), std::logic_error);

    // Capture a device-to-device copy from src to dst.
    graph.begin_capture(stream);
    CHECK(amiom::Graph::is_capturing(stream));
    AMIOM_HIP_CHECK(hipMemcpyAsync(dst.data(), src.data(), src.byte_size(), hipMemcpyDeviceToDevice, stream.raw()));
    graph.end_capture(stream);
    CHECK_FALSE(amiom::Graph::is_capturing(stream));
    CHECK(graph.is_captured());

    const std::size_t allocated_before_replay = dev.allocated_bytes();

    // Replay 1: populate src with pattern A, replay graph, verify dst receives pattern A.
    std::vector<float> pattern_a(kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
        pattern_a[i] = static_cast<float>(i + 1);
    }
    amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{pattern_a}), src);
    graph.replay(stream);
    stream.synchronize();
    CHECK(dst.to_vector<float>(&stream) == pattern_a);
    CHECK(dev.allocated_bytes() == allocated_before_replay);

    // Replay 2: populate src with pattern B, replay same graph, verify dst receives pattern B.
    std::vector<float> pattern_b(kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
        pattern_b[i] = static_cast<float>(i) * -3.5f;
    }
    amiom::copy_to_device(stream, std::as_bytes(std::span<const float>{pattern_b}), src);
    graph.replay(stream);
    stream.synchronize();
    CHECK(dst.to_vector<float>(&stream) == pattern_b);
    CHECK(dev.allocated_bytes() == allocated_before_replay);

    // Release clears captured state.
    graph.release();
    CHECK_FALSE(graph.is_captured());
    CHECK_THROWS_AS(graph.replay(stream), std::logic_error);

    // Destructor aborts an abandoned capture cleanly so the stream is usable afterward.
    {
        amiom::Graph abandoned(dev);
        abandoned.begin_capture(stream);
        CHECK(amiom::Graph::is_capturing(stream));
    }
    CHECK_FALSE(amiom::Graph::is_capturing(stream));
    CHECK_NOTHROW(stream.synchronize());
}

TEST_CASE("Event::query reports completion non-blockingly and rejects moved-from events") {
    amiom::Device dev(0);
    amiom::Event ev(dev, /*enable_timing=*/false);

    // Unrecorded HIP event is ready immediately.
    CHECK(ev.query());

    constexpr std::size_t kBytes = 1024;
    std::vector<std::byte> src(kBytes, std::byte{0x5A});
    amiom::Tensor t = amiom::create_device_tensor(amiom::Shape{kBytes}, amiom::DataType::U8, dev);
    amiom::copy_to_device(dev.transfer_stream(), src, t);
    ev.record(dev.transfer_stream());
    ev.synchronize();
    CHECK(ev.query());

    amiom::Event moved(std::move(ev));
    CHECK(moved.query());
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move) -- verifies moved-from guard
    CHECK_THROWS_AS((void)ev.query(), std::logic_error);
}

TEST_CASE("copy_to_host slice overload reads arbitrary byte subranges and validates bounds") {
    amiom::Device dev(0);
    constexpr std::size_t kBytes = 4096;
    std::vector<std::byte> src(kBytes);
    for (std::size_t i = 0; i < kBytes; ++i) {
        src[i] = static_cast<std::byte>((i * 29u + 13u) & 0xFFu);
    }

    amiom::Tensor t = amiom::create_device_tensor(amiom::Shape{kBytes}, amiom::DataType::U8, dev);
    amiom::copy_to_device(dev.transfer_stream(), src, t);
    dev.transfer_stream().synchronize();

    // Non-zero offset subrange readback (blocking and non-blocking).
    std::vector<std::byte> mid(512);
    amiom::copy_to_host(dev.transfer_stream(), t, 768, mid, /*blocking=*/true);
    CHECK(std::equal(mid.begin(), mid.end(), src.begin() + 768));

    std::vector<std::byte> tail(1024);
    amiom::copy_to_host(dev.transfer_stream(), t, kBytes - 1024, tail, /*blocking=*/false);
    amiom::Event done(dev, false);
    done.record(dev.transfer_stream());
    done.synchronize();
    CHECK(done.query());
    CHECK(std::equal(tail.begin(), tail.end(), src.end() - 1024));

    // Zero-length slice at end offset is valid.
    std::span<std::byte> empty_span{};
    CHECK_NOTHROW(amiom::copy_to_host(dev.transfer_stream(), t, kBytes, empty_span, true));

    // Out-of-bounds slices throw std::invalid_argument.
    std::vector<std::byte> too_big(64);
    CHECK_THROWS_AS(amiom::copy_to_host(dev.transfer_stream(), t, kBytes - 32, too_big, true), std::invalid_argument);
    CHECK_THROWS_AS(amiom::copy_to_host(dev.transfer_stream(), t, kBytes + 1, empty_span, true), std::invalid_argument);

    // Empty tensor throws std::invalid_argument.
    amiom::Tensor empty_tensor;
    CHECK_THROWS_AS(amiom::copy_to_host(dev.transfer_stream(), empty_tensor, 0, too_big, true), std::invalid_argument);
}
