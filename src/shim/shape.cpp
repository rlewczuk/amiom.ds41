// SPDX-License-Identifier: Apache-2.0

#include "amiom/shape.hpp"

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace amiom {

Shape::Shape(std::initializer_list<std::size_t> dims) : dims_(dims) {}

Shape::Shape(std::span<const std::size_t> dims) : dims_(dims.begin(), dims.end()) {}

Shape::Shape(std::vector<std::size_t> dims) noexcept : dims_(std::move(dims)) {}

std::size_t Shape::numel() const {
    for (const std::size_t dim : dims_) {
        if (dim == 0) {
            return 0;
        }
    }

    std::size_t product = 1;
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    for (const std::size_t dim : dims_) {
        if (dim > kMax / product) {
            throw std::overflow_error("Shape::numel overflow for shape " + to_string());
        }
        product *= dim;
    }
    return product;
}

std::vector<std::size_t> Shape::row_major_strides() const {
    if (dims_.empty()) {
        return {};
    }

    std::vector<std::size_t> strides(dims_.size(), 1);
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    for (std::size_t i = dims_.size() - 1; i > 0; --i) {
        const std::size_t prev_stride = strides[i];
        const std::size_t dim = dims_[i];
        if (prev_stride != 0 && dim > kMax / prev_stride) {
            throw std::overflow_error("Shape::row_major_strides overflow for shape " + to_string());
        }
        strides[i - 1] = prev_stride * dim;
    }
    return strides;
}

std::string Shape::to_string() const {
    std::string out = "[";
    for (std::size_t i = 0; i < dims_.size(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += std::to_string(dims_[i]);
    }
    out += ']';
    return out;
}

}  // namespace amiom
