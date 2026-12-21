// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/weights_detail.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "amiom/loader/error.hpp"
#include "amiom/loader/quant_format.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"

namespace amiom::model::detail {

namespace {

constexpr const char* kLoadPrefix = "weight loader: ";

}  // namespace

std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string("amiom::model: size overflow in ") + what);
    }
    return a * b;
}

std::size_t checked_add(std::size_t a, std::size_t b, const char* what) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::overflow_error(std::string("amiom::model: size overflow in ") + what);
    }
    return a + b;
}

bool is_ggml_quant(gguf::Type type) { return gguf::traits(type).block_elems > 1u; }

bool is_supported_bf16_decode_type(gguf::Type type) noexcept {
    switch (type) {
        case gguf::Type::BF16:
        case gguf::Type::F32:
        case gguf::Type::F16:
        case gguf::Type::Q8_0:
        case gguf::Type::Q6_K: return true;
        default: return false;
    }
}

DataType require_mapped_dtype(gguf::Type type, std::string_view tensor_name) {
    const auto dt = gguf_to_dtype(type);
    if (!dt.has_value()) {
        throw std::invalid_argument(
            std::string(kLoadPrefix) + "unmapped DataType for tensor '" + std::string(tensor_name) + "'");
    }
    return *dt;
}

void require_gpu_quant_kernel(gguf::Type type, std::string_view tensor_name) {
    if (!is_ggml_quant(type)) {
        return;
    }
    const auto caps = QuantFormatRegistry::instance().capabilities(type);
    const auto dt = gguf_to_dtype(type);
    if ((caps & QuantCapability::kHasGpuKernel) == 0u || !dt.has_value() ||
        ops::find_gpu_quant_kernel(*dt) == nullptr) {
        throw std::invalid_argument(
            std::string(kLoadPrefix) + "tensor '" + std::string(tensor_name) + "' uses unsupported GGML quant " +
            std::string(gguf::type_name(type)) + " (no registered GPU kernel)");
    }
}

ShardTensor require_tensor(const WeightReadSource& src, std::string_view name) {
    const auto found = src.find(name);
    if (!found.has_value() || found->info == nullptr) {
        throw LoadError(src.source_path(), "missing required tensor '" + std::string(name) + "'");
    }
    return *found;
}

void check_ne_1d(const WeightReadSource& src, const ShardTensor& st, std::size_t expected0) {
    if (st.info->ne.size() != 1u || st.info->ne[0] != expected0) {
        throw LoadError(src.tensor_path(st), st.info->name + ": expected 1-D ne=[" + std::to_string(expected0) + "]");
    }
}

void check_ne_2d(
    const WeightReadSource& src, const ShardTensor& st, std::size_t expected_cols, std::size_t expected_rows) {
    if (st.info->ne.size() != 2u || st.info->ne[0] != expected_cols || st.info->ne[1] != expected_rows) {
        throw LoadError(
            src.tensor_path(st),
            st.info->name + ": expected 2-D ne=[" + std::to_string(expected_cols) + ", " +
                std::to_string(expected_rows) + "]");
    }
}

void check_ne_3d(
    const WeightReadSource& src,
    const ShardTensor& st,
    std::size_t expected0,
    std::size_t expected1,
    std::size_t expected2) {
    if (st.info->ne.size() != 3u || st.info->ne[0] != expected0 || st.info->ne[1] != expected1 ||
        st.info->ne[2] != expected2) {
        throw LoadError(
            src.tensor_path(st),
            st.info->name + ": expected 3-D ne=[" + std::to_string(expected0) + ", " + std::to_string(expected1) +
                ", " + std::to_string(expected2) + "]");
    }
}

void check_wo_a_shape(const WeightReadSource& src, const ShardTensor& st, const Tp4Geometry& geom) {
    const std::size_t full_groups =
        checked_mul(static_cast<std::size_t>(geom.world_size), geom.o_groups_local, "wo_a full groups");
    const std::size_t total_rows = checked_mul(full_groups, geom.o_lora_rank, "wo_a total rows");
    const bool ok_2d = st.info->ne.size() == 2u && st.info->ne[0] == geom.wo_a_group_in && st.info->ne[1] == total_rows;
    const bool ok_3d = st.info->ne.size() == 3u && st.info->ne[0] == geom.wo_a_group_in &&
                       st.info->ne[1] == geom.o_lora_rank && st.info->ne[2] == full_groups;
    if (!ok_2d && !ok_3d) {
        throw LoadError(
            src.tensor_path(st),
            st.info->name + ": expected 2-D [group_in, o_groups*o_lora] or 3-D [group_in, o_lora, o_groups]");
    }
}

Tensor upload_bytes(Device& dev, std::span<const std::byte> src, Shape shape, DataType dtype) {
    Tensor t = create_device_tensor(std::move(shape), dtype, dev);
    if (!src.empty()) {
        copy_to_device(dev.transfer_stream(), src, t, 0);
        dev.transfer_stream().synchronize();
    }
    return t;
}

std::vector<Tensor> load_replicated_f32(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    const ShardTensor& st,
    const Shape& shape,
    io::AlignedBuffer& io_buf) {
    if (shape.rank() == 1u) {
        check_ne_1d(src, st, shape[0]);
    } else if (shape.rank() == 2u) {
        check_ne_2d(src, st, shape[1], shape[0]);
    } else {
        throw std::invalid_argument("load_replicated_f32: unsupported shape rank");
    }

    const std::span<const std::byte> raw = src.read_tensor(st, io_buf);
    std::vector<float> tmp;
    std::span<const std::byte> upload_span = raw;
    if (st.info->type != gguf::Type::F32) {
        const std::size_t rows = (shape.rank() == 1u) ? 1u : shape[0];
        const std::size_t cols = (shape.rank() == 1u) ? shape[0] : shape[1];
        tmp.resize(checked_mul(rows, cols, "replicated f32 decode"));
        decode_rows_to_f32(st.info->type, raw, rows, cols, tmp);
        upload_span = std::as_bytes(std::span<const float>{tmp});
    }

    std::vector<Tensor> out;
    out.reserve(devices.size());
    for (Device* dev : devices) {
        out.push_back(upload_bytes(*dev, upload_span, shape, DataType::F32));
    }
    return out;
}

std::vector<Tensor> load_sharded_1d_f32(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    const ShardTensor& st,
    std::size_t full_len,
    std::size_t local_len,
    io::AlignedBuffer& io_buf) {
    check_ne_1d(src, st, full_len);
    const std::span<const std::byte> raw = src.read_tensor(st, io_buf);
    std::vector<float> full_f32(full_len);
    decode_rows_to_f32(st.info->type, raw, 1u, full_len, full_f32);

    std::vector<Tensor> out;
    out.reserve(devices.size());
    for (std::size_t r = 0; r < devices.size(); ++r) {
        const auto slice = std::span<const float>(full_f32.data() + r * local_len, local_len);
        out.push_back(upload_bytes(*devices[r], std::as_bytes(slice), Shape{local_len}, DataType::F32));
    }
    return out;
}

std::vector<Tensor> load_replicated_bf16(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    const ShardTensor& st,
    std::size_t rows,
    std::size_t cols,
    io::AlignedBuffer& io_buf) {
    check_ne_2d(src, st, cols, rows);
    require_gpu_quant_kernel(st.info->type, st.info->name);

    const std::span<const std::byte> raw = src.read_tensor(st, io_buf);
    std::vector<std::uint16_t> tmp;
    std::span<const std::byte> upload_span = raw;
    if (st.info->type != gguf::Type::BF16) {
        tmp.resize(checked_mul(rows, cols, "replicated bf16"));
        decode_rows_to_bf16(st.info->type, raw, rows, cols, tmp);
        upload_span = std::as_bytes(std::span<const std::uint16_t>{tmp});
    }

    std::vector<Tensor> out;
    out.reserve(devices.size());
    for (Device* dev : devices) {
        out.push_back(upload_bytes(*dev, upload_span, Shape{rows, cols}, DataType::BF16));
    }
    return out;
}

DenseMatrixWeight upload_fp8_result(Device& dev, const Fp8RepackResult& repacked) {
    DenseMatrixWeight w;
    w.kind = DenseMatrixWeight::Kind::Fp8;
    w.fp8.codes = upload_bytes(
        dev,
        std::as_bytes(std::span<const std::uint8_t>{repacked.codes}),
        Shape{repacked.n, repacked.k},
        DataType::F8_E4M3);
    w.fp8.scales = upload_bytes(
        dev,
        std::as_bytes(std::span<const std::uint8_t>{repacked.scales}),
        Shape{repacked.scale_rows, repacked.scale_cols},
        DataType::U8);
    return w;
}

std::vector<DenseMatrixWeight> load_col_parallel_matrix(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    const ShardTensor& st,
    std::size_t rows_full,
    std::size_t cols,
    bool allow_fp8_repack,
    bool enable_fp8_repack,
    Fp8RepackStats& stats,
    io::AlignedBuffer& io_buf) {
    check_ne_2d(src, st, cols, rows_full);
    require_gpu_quant_kernel(st.info->type, st.info->name);

    const std::size_t ws = devices.size();
    if (rows_full % ws != 0u) {
        throw std::invalid_argument(
            "load_col_parallel_matrix: rows=" + std::to_string(rows_full) + " not divisible by world_size");
    }
    const std::size_t rows_local = rows_full / ws;
    const std::size_t row_bytes = gguf_row_bytes(st.info->type, cols);
    const std::size_t slice_bytes = checked_mul(rows_local, row_bytes, "col-parallel slice bytes");

    std::vector<DenseMatrixWeight> out(ws);
    if (allow_fp8_repack && enable_fp8_repack && st.info->type == gguf::Type::BF16) {
        ++stats.attempted_matrices;
        std::vector<Fp8RepackResult> repacks(ws);
        bool all_exact = true;
        for (std::size_t r = 0; r < ws; ++r) {
            const std::span<const std::byte> raw = src.read_range(st, r * slice_bytes, slice_bytes, io_buf);
            std::vector<std::uint16_t> bf16(checked_mul(rows_local, cols, "col-parallel repack"));
            std::memcpy(bf16.data(), raw.data(), slice_bytes);
            repacks[r] = repack_bf16_to_fp8(bf16, rows_local, cols);
            if (!repacks[r].exact) {
                all_exact = false;
                break;
            }
        }
        if (all_exact) {
            std::size_t saved = 0;
            for (std::size_t r = 0; r < ws; ++r) {
                out[r] = upload_fp8_result(*devices[r], repacks[r]);
                const std::size_t fp8_bytes = out[r].byte_size();
                if (slice_bytes > fp8_bytes) {
                    saved += slice_bytes - fp8_bytes;
                }
            }
            ++stats.repacked_matrices;
            stats.bytes_saved += saved;
            return out;
        }
        ++stats.fallback_matrices;
    }

    const bool ggml = is_ggml_quant(st.info->type);
    const DataType target_dt = ggml ? require_mapped_dtype(st.info->type, st.info->name) : DataType::BF16;
    const DenseMatrixWeight::Kind target_kind =
        ggml ? DenseMatrixWeight::Kind::GgmlQuant : DenseMatrixWeight::Kind::Bf16;

    std::vector<std::uint16_t> tmp;
    for (std::size_t r = 0; r < ws; ++r) {
        const std::span<const std::byte> raw = src.read_range(st, r * slice_bytes, slice_bytes, io_buf);
        std::span<const std::byte> upload_span = raw;
        if (!ggml && st.info->type != gguf::Type::BF16) {
            tmp.resize(checked_mul(rows_local, cols, "col-parallel bf16 decode"));
            decode_rows_to_bf16(st.info->type, raw, rows_local, cols, tmp);
            upload_span = std::as_bytes(std::span<const std::uint16_t>{tmp});
        }
        out[r].kind = target_kind;
        out[r].raw = upload_bytes(*devices[r], upload_span, Shape{rows_local, cols}, target_dt);
    }
    return out;
}

std::vector<DenseMatrixWeight> load_row_parallel_matrix(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    const ShardTensor& st,
    std::size_t rows,
    std::size_t cols_full,
    bool allow_fp8_repack,
    bool enable_fp8_repack,
    Fp8RepackStats& stats,
    io::AlignedBuffer& io_buf) {
    check_ne_2d(src, st, cols_full, rows);
    require_gpu_quant_kernel(st.info->type, st.info->name);

    const std::size_t ws = devices.size();
    if (cols_full % ws != 0u) {
        throw std::invalid_argument(
            "load_row_parallel_matrix: cols=" + std::to_string(cols_full) + " not divisible by world_size");
    }
    const std::size_t cols_local = cols_full / ws;
    const std::span<const std::byte> full_raw = src.read_tensor(st, io_buf);

    std::vector<DenseMatrixWeight> out(ws);
    if (allow_fp8_repack && enable_fp8_repack && st.info->type == gguf::Type::BF16) {
        ++stats.attempted_matrices;
        std::vector<std::vector<std::byte>> slices(ws);
        std::vector<Fp8RepackResult> repacks(ws);
        bool all_exact = true;
        for (std::size_t r = 0; r < ws; ++r) {
            if (ws == 1u) {
                slices[r].assign(full_raw.begin(), full_raw.end());
            } else {
                slices[r] =
                    slice_row_parallel_bytes(gguf::Type::BF16, full_raw, rows, cols_full, r * cols_local, cols_local);
            }
            std::vector<std::uint16_t> bf16(checked_mul(rows, cols_local, "row-parallel repack"));
            std::memcpy(bf16.data(), slices[r].data(), slices[r].size());
            repacks[r] = repack_bf16_to_fp8(bf16, rows, cols_local);
            if (!repacks[r].exact) {
                all_exact = false;
                break;
            }
        }
        if (all_exact) {
            std::size_t saved = 0;
            const std::size_t bf16_slice_bytes =
                checked_mul(checked_mul(rows, cols_local, "row-parallel bf16"), 2u, "row-parallel bf16");
            for (std::size_t r = 0; r < ws; ++r) {
                out[r] = upload_fp8_result(*devices[r], repacks[r]);
                const std::size_t fp8_bytes = out[r].byte_size();
                if (bf16_slice_bytes > fp8_bytes) {
                    saved += bf16_slice_bytes - fp8_bytes;
                }
            }
            ++stats.repacked_matrices;
            stats.bytes_saved += saved;
            return out;
        }
        ++stats.fallback_matrices;
    }

    const gguf::TypeTraits tr = gguf::traits(st.info->type);
    const bool keep_ggml = (tr.block_elems > 1u) && (cols_local % tr.block_elems == 0u);
    if (keep_ggml) {
        const DataType dt = require_mapped_dtype(st.info->type, st.info->name);
        for (std::size_t r = 0; r < ws; ++r) {
            out[r].kind = DenseMatrixWeight::Kind::GgmlQuant;
            if (ws == 1u) {
                out[r].raw = upload_bytes(*devices[r], full_raw, Shape{rows, cols_local}, dt);
            } else {
                const auto sliced =
                    slice_row_parallel_bytes(st.info->type, full_raw, rows, cols_full, r * cols_local, cols_local);
                out[r].raw = upload_bytes(*devices[r], sliced, Shape{rows, cols_local}, dt);
            }
        }
        return out;
    }

    std::vector<std::uint16_t> full_bf16;
    std::span<const std::byte> bf16_bytes = full_raw;
    if (st.info->type != gguf::Type::BF16) {
        full_bf16.resize(checked_mul(rows, cols_full, "row-parallel bf16 decode"));
        decode_rows_to_bf16(st.info->type, full_raw, rows, cols_full, full_bf16);
        bf16_bytes = std::as_bytes(std::span<const std::uint16_t>{full_bf16});
    }
    for (std::size_t r = 0; r < ws; ++r) {
        out[r].kind = DenseMatrixWeight::Kind::Bf16;
        if (ws == 1u) {
            out[r].raw = upload_bytes(*devices[r], bf16_bytes, Shape{rows, cols_local}, DataType::BF16);
        } else {
            const auto sliced =
                slice_row_parallel_bytes(gguf::Type::BF16, bf16_bytes, rows, cols_full, r * cols_local, cols_local);
            out[r].raw = upload_bytes(*devices[r], sliced, Shape{rows, cols_local}, DataType::BF16);
        }
    }
    return out;
}

std::vector<Tensor> load_wo_a_sharded_bf16(
    const WeightReadSource& src,
    std::span<Device* const> devices,
    const ShardTensor& st,
    const Tp4Geometry& geom,
    io::AlignedBuffer& io_buf) {
    check_wo_a_shape(src, st, geom);
    require_gpu_quant_kernel(st.info->type, st.info->name);

    const std::size_t local_rows = checked_mul(geom.o_groups_local, geom.o_lora_rank, "wo_a local rows");
    const std::size_t row_bytes = gguf_row_bytes(st.info->type, geom.wo_a_group_in);
    const std::size_t slice_bytes = checked_mul(local_rows, row_bytes, "wo_a slice bytes");

    std::vector<Tensor> out;
    out.reserve(devices.size());
    std::vector<std::uint16_t> bf16_buf;
    for (std::size_t r = 0; r < devices.size(); ++r) {
        const std::span<const std::byte> raw = src.read_range(st, r * slice_bytes, slice_bytes, io_buf);
        std::span<const std::byte> upload_span = raw;
        if (st.info->type != gguf::Type::BF16) {
            bf16_buf.resize(checked_mul(local_rows, geom.wo_a_group_in, "wo_a bf16 upcast"));
            decode_rows_to_bf16(st.info->type, raw, local_rows, geom.wo_a_group_in, bf16_buf);
            upload_span = std::as_bytes(std::span<const std::uint16_t>{bf16_buf});
        }
        out.push_back(upload_bytes(
            *devices[r],
            upload_span,
            Shape{geom.o_groups_local, geom.o_lora_rank, geom.wo_a_group_in},
            DataType::BF16));
    }
    return out;
}

}  // namespace amiom::model::detail
