// SPDX-License-Identifier: Apache-2.0

#include "amiom/graph.hpp"

#include <stdexcept>

#include "amiom/device.hpp"
#include "amiom/error.hpp"
#include "amiom/stream.hpp"
#include "shim/scoped_device.hpp"

namespace amiom {

Graph::~Graph() noexcept { release(); }

Graph::Graph(Graph&& other) noexcept :
    device_(other.device_), graph_(other.graph_), exec_(other.exec_), capturing_stream_(other.capturing_stream_) {
    other.device_ = nullptr;
    other.graph_ = nullptr;
    other.exec_ = nullptr;
    other.capturing_stream_ = nullptr;
}

Graph& Graph::operator=(Graph&& other) noexcept {
    if (this != &other) {
        release();
        device_ = other.device_;
        graph_ = other.graph_;
        exec_ = other.exec_;
        capturing_stream_ = other.capturing_stream_;
        other.device_ = nullptr;
        other.graph_ = nullptr;
        other.exec_ = nullptr;
        other.capturing_stream_ = nullptr;
    }
    return *this;
}

void Graph::begin_capture(Stream& stream) {
    if (device_ == nullptr) {
        throw std::logic_error("Cannot begin_capture on a moved-from amiom::Graph");
    }
    if (stream.raw() == nullptr) {
        throw std::logic_error("Cannot begin_capture on a moved-from amiom::Stream");
    }
    if (&stream.device() != device_) {
        throw std::invalid_argument("Graph::begin_capture requires stream and graph to belong to the same Device");
    }
    if (capturing_stream_ != nullptr) {
        throw std::logic_error("Graph::begin_capture called while capture is already active");
    }

    detail::ScopedDevice guard(device_->ordinal());
    AMIOM_HIP_CHECK(hipStreamBeginCapture(stream.raw(), hipStreamCaptureModeThreadLocal));
    capturing_stream_ = stream.raw();
}

void Graph::end_capture(Stream& stream) {
    if (device_ == nullptr) {
        throw std::logic_error("Cannot end_capture on a moved-from amiom::Graph");
    }
    if (stream.raw() == nullptr) {
        throw std::logic_error("Cannot end_capture on a moved-from amiom::Stream");
    }
    if (&stream.device() != device_) {
        throw std::invalid_argument("Graph::end_capture requires stream and graph to belong to the same Device");
    }
    if (capturing_stream_ == nullptr || capturing_stream_ != stream.raw()) {
        throw std::logic_error("Graph::end_capture called without a matching active begin_capture on this stream");
    }

    detail::ScopedDevice guard(device_->ordinal());
    hipGraph_t new_graph = nullptr;
    const hipError_t end_err = hipStreamEndCapture(stream.raw(), &new_graph);
    capturing_stream_ = nullptr;
    if (end_err != hipSuccess) {
        if (new_graph != nullptr) {
            (void)hipGraphDestroy(new_graph);
        }
        AMIOM_HIP_CHECK(end_err);
    }

    hipGraphExec_t new_exec = nullptr;
    const hipError_t inst_err = hipGraphInstantiate(&new_exec, new_graph, nullptr, nullptr, 0);
    if (inst_err != hipSuccess) {
        (void)hipGraphDestroy(new_graph);
        AMIOM_HIP_CHECK(inst_err);
    }

    if (exec_ != nullptr) {
        (void)hipGraphExecDestroy(exec_);
    }
    if (graph_ != nullptr) {
        (void)hipGraphDestroy(graph_);
    }
    graph_ = new_graph;
    exec_ = new_exec;
}

void Graph::replay(Stream& stream) const {
    if (device_ == nullptr) {
        throw std::logic_error("Cannot replay a moved-from amiom::Graph");
    }
    if (stream.raw() == nullptr) {
        throw std::logic_error("Cannot replay a Graph on a moved-from amiom::Stream");
    }
    if (&stream.device() != device_) {
        throw std::invalid_argument("Graph::replay requires stream and graph to belong to the same Device");
    }
    if (exec_ == nullptr) {
        throw std::logic_error("Cannot replay an uncaptured amiom::Graph");
    }

    detail::ScopedDevice guard(device_->ordinal());
    AMIOM_HIP_CHECK(hipGraphLaunch(exec_, stream.raw()));
}

void Graph::release() noexcept {
    if (device_ == nullptr) {
        return;
    }
    detail::ScopedDeviceNoThrow guard(device_->ordinal());
    if (capturing_stream_ != nullptr) {
        hipGraph_t abandoned = nullptr;
        (void)hipStreamEndCapture(capturing_stream_, &abandoned);
        if (abandoned != nullptr) {
            (void)hipGraphDestroy(abandoned);
        }
        capturing_stream_ = nullptr;
    }
    if (exec_ != nullptr) {
        (void)hipGraphExecDestroy(exec_);
        exec_ = nullptr;
    }
    if (graph_ != nullptr) {
        (void)hipGraphDestroy(graph_);
        graph_ = nullptr;
    }
}

bool Graph::is_capturing(const Stream& stream) {
    if (stream.raw() == nullptr) {
        return false;
    }
    detail::ScopedDevice guard(stream.device().ordinal());
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    AMIOM_HIP_CHECK(hipStreamIsCapturing(stream.raw(), &status));
    return status != hipStreamCaptureStatusNone;
}

}  // namespace amiom
