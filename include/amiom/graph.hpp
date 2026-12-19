// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>

namespace amiom {

class Device;
class Stream;

class Graph {
public:
    explicit Graph(Device& device) noexcept : device_(&device) {}
    ~Graph() noexcept;

    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    Graph(Graph&& other) noexcept;
    Graph& operator=(Graph&& other) noexcept;

    [[nodiscard]] Device& device() const noexcept { return *device_; }

    void begin_capture(Stream& stream);
    void end_capture(Stream& stream);
    void replay(Stream& stream) const;
    void release() noexcept;

    [[nodiscard]] bool is_captured() const noexcept { return exec_ != nullptr; }
    [[nodiscard]] static bool is_capturing(const Stream& stream);

private:
    Device* device_ = nullptr;
    hipGraph_t graph_ = nullptr;
    hipGraphExec_t exec_ = nullptr;
    hipStream_t capturing_stream_ = nullptr;
};

}  // namespace amiom
