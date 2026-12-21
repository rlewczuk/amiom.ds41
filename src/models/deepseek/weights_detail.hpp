// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/loader/gguf.hpp"
#include "amiom/loader/gguf_set.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"
#include "models/deepseek/fp8_repack.hpp"
#include "models/deepseek/weights.hpp"

namespace amiom::model::detail {

[[nodiscard]] std::size_t checked_mul(std::size_t a, std::size_t b, const char* what);
[[nodiscard]] std::size_t checked_add(std::size_t a, std::size_t b, const char* what);

// Read adapter over a GGUF weight source shared by the Backbone and DSpark loaders:
// the Backbone and embedded DSpark loaders read a GgufSet, while standalone DSpark reads
// a single dflash file through io::DirectReader.
class WeightReadSource {
public:
    virtual ~WeightReadSource() = default;

    [[nodiscard]] virtual std::optional<ShardTensor> find(std::string_view name) const = 0;
    [[nodiscard]] virtual std::filesystem::path source_path() const = 0;
    [[nodiscard]] virtual std::filesystem::path tensor_path(const ShardTensor& st) const = 0;
    [[nodiscard]] virtual std::span<const std::byte> read_range(
        const ShardTensor& st, std::uint64_t rel_offset, std::uint64_t size, io::AlignedBuffer& buf) const = 0;

    [[nodiscard]] std::span<const std::byte> read_tensor(const ShardTensor& st, io::AlignedBuffer& buf) const {
        return read_range(st, 0u, st.info->size, buf);
    }
};

class GgufSetSource final : public WeightReadSource {
public:
    explicit GgufSetSource(const GgufSet& set) : set_(&set) {}

    [[nodiscard]] std::optional<ShardTensor> find(std::string_view name) const override { return set_->find(name); }
    [[nodiscard]] std::filesystem::path source_path() const override { return set_->shard_paths().front(); }
    [[nodiscard]] std::filesystem::path tensor_path(const ShardTensor& st) const override {
        return set_->shard_paths()[st.shard];
    }
    [[nodiscard]] std::span<const std::byte> read_range(
        const ShardTensor& st, std::uint64_t rel_offset, std::uint64_t size, io::AlignedBuffer& buf) const override {
        return set_->read(FileRange{st.shard, st.info->offset + rel_offset, size}, buf);
    }

private:
    const GgufSet* set_;
};

[[nodiscard]] bool is_ggml_quant(gguf::Type type);
[[nodiscard]] bool is_supported_bf16_decode_type(gguf::Type type) noexcept;
[[nodiscard]] DataType require_mapped_dtype(gguf::Type type, std::string_view tensor_name);
void require_gpu_quant_kernel(gguf::Type type, std::string_view tensor_name);

[[nodiscard]] ShardTensor require_tensor(const WeightReadSource& src, std::string_view name);
void check_ne_1d(const WeightReadSource& src, const ShardTensor& st, std::size_t expected0);
void check_ne_2d(
    const WeightReadSource& src, const ShardTensor& st, std::size_t expected_cols, std::size_t expected_rows);
void check_ne_3d(
    const WeightReadSource& src,
    const ShardTensor& st,
    std::size_t expected0,
    std::size_t expected1,
    std::size_t expected2);
void check_wo_a_shape(const WeightReadSource& src, const ShardTensor& st, const Tp4Geometry& geom);

[[nodiscard]] Tensor upload_bytes(Device& dev, std::span<const std::byte> src, Shape shape, DataType dtype);

[[nodiscard]] std::vector<Tensor> load_replicated_f32(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    const ShardTensor& st,
    const Shape& shape,
    io::AlignedBuffer& io_buf);
[[nodiscard]] std::vector<Tensor> load_sharded_1d_f32(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    const ShardTensor& st,
    std::size_t full_len,
    std::size_t local_len,
    io::AlignedBuffer& io_buf);
[[nodiscard]] std::vector<Tensor> load_replicated_bf16(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    const ShardTensor& st,
    std::size_t rows,
    std::size_t cols,
    io::AlignedBuffer& io_buf);
[[nodiscard]] DenseMatrixWeight upload_fp8_result(Device& dev, const Fp8RepackResult& repacked);
[[nodiscard]] std::vector<DenseMatrixWeight> load_col_parallel_matrix(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    const ShardTensor& st,
    std::size_t rows_full,
    std::size_t cols,
    bool allow_fp8_repack,
    bool enable_fp8_repack,
    Fp8RepackStats& stats,
    io::AlignedBuffer& io_buf);
[[nodiscard]] std::vector<DenseMatrixWeight> load_row_parallel_matrix(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    const ShardTensor& st,
    std::size_t rows,
    std::size_t cols_full,
    bool allow_fp8_repack,
    bool enable_fp8_repack,
    Fp8RepackStats& stats,
    io::AlignedBuffer& io_buf);
[[nodiscard]] std::vector<Tensor> load_wo_a_sharded_bf16(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    const ShardTensor& st,
    const Tp4Geometry& geom,
    io::AlignedBuffer& io_buf);

// Name-based overloads resolve the tensor by name before validating its shape.
inline std::vector<Tensor> load_replicated_f32(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    std::string_view name,
    const Shape& shape,
    io::AlignedBuffer& io_buf) {
    return load_replicated_f32(src, devices, require_tensor(src, name), shape, io_buf);
}

inline std::vector<Tensor> load_sharded_1d_f32(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    std::string_view name,
    std::size_t full_len,
    std::size_t local_len,
    io::AlignedBuffer& io_buf) {
    return load_sharded_1d_f32(src, devices, require_tensor(src, name), full_len, local_len, io_buf);
}

inline std::vector<Tensor> load_replicated_bf16(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    std::string_view name,
    std::size_t rows,
    std::size_t cols,
    io::AlignedBuffer& io_buf) {
    return load_replicated_bf16(src, devices, require_tensor(src, name), rows, cols, io_buf);
}

inline std::vector<DenseMatrixWeight> load_col_parallel_matrix(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    std::string_view name,
    std::size_t rows_full,
    std::size_t cols,
    bool allow_fp8_repack,
    bool enable_fp8_repack,
    Fp8RepackStats& stats,
    io::AlignedBuffer& io_buf) {
    return load_col_parallel_matrix(
        src, devices, require_tensor(src, name), rows_full, cols, allow_fp8_repack, enable_fp8_repack, stats, io_buf);
}

inline std::vector<DenseMatrixWeight> load_row_parallel_matrix(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    std::string_view name,
    std::size_t rows,
    std::size_t cols_full,
    bool allow_fp8_repack,
    bool enable_fp8_repack,
    Fp8RepackStats& stats,
    io::AlignedBuffer& io_buf) {
    return load_row_parallel_matrix(
        src, devices, require_tensor(src, name), rows, cols_full, allow_fp8_repack, enable_fp8_repack, stats, io_buf);
}

inline std::vector<Tensor> load_wo_a_sharded_bf16(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    std::string_view name,
    const Tp4Geometry& geom,
    io::AlignedBuffer& io_buf) {
    return load_wo_a_sharded_bf16(src, devices, require_tensor(src, name), geom, io_buf);
}

}  // namespace amiom::model::detail
