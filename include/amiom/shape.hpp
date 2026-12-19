// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

namespace amiom {

class Shape {
public:
    Shape() = default;
    Shape(std::initializer_list<std::size_t> dims);
    explicit Shape(std::span<const std::size_t> dims);
    explicit Shape(std::vector<std::size_t> dims) noexcept;

    [[nodiscard]] std::size_t rank() const noexcept { return dims_.size(); }
    [[nodiscard]] std::span<const std::size_t> dims() const noexcept { return dims_; }
    [[nodiscard]] std::size_t operator[](std::size_t index) const noexcept { return dims_[index]; }

    [[nodiscard]] std::size_t numel() const;
    [[nodiscard]] std::vector<std::size_t> row_major_strides() const;
    [[nodiscard]] std::string to_string() const;

    [[nodiscard]] bool operator==(const Shape& other) const = default;

private:
    std::vector<std::size_t> dims_;
};

}  // namespace amiom
