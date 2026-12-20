// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/weights.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/loader/error.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/loader/quant_format.hpp"
#include "amiom/loader/ue8m0.hpp"
#include "amiom/ops/moe_ggml_quants.hpp"
#include "models/deepseek/fp8_repack.hpp"

namespace amiom::model {

namespace {

constexpr std::size_t kAutoReserveMaxBytes = std::size_t{7} * 1024u * 1024u * 1024u;

[[nodiscard]] std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string("amiom::model: size overflow in ") + what);
    }
    return a * b;
}

[[nodiscard]] std::size_t checked_add(std::size_t a, std::size_t b, const char* what) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::overflow_error(std::string("amiom::model: size overflow in ") + what);
    }
    return a + b;
}

[[nodiscard]] std::uint16_t load_u16(const std::byte* p) noexcept {
    std::uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

[[nodiscard]] float load_f32(const std::byte* p) noexcept {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Exact IEEE-754 binary16 -> binary32 conversion.
[[nodiscard]] float fp16_to_fp32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        const float val = std::ldexp(static_cast<float>(mant), -24);
        return (sign != 0u) ? -val : val;
    }
    if (exp == 31u) {
        const std::uint32_t f = sign | 0x7F800000u | (mant << 13);
        return std::bit_cast<float>(f);
    }
    const std::uint32_t f = sign | ((exp + 112u) << 23) | (mant << 13);
    return std::bit_cast<float>(f);
}

void dequant_q8_0_row_to_bf16(const std::byte* src, std::size_t cols, std::uint16_t* dst) noexcept {
    constexpr std::size_t kBlockElems = 32;
    constexpr std::size_t kBlockBytes = 34;
    const std::size_t n_blocks = cols / kBlockElems;
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::byte* blk = src + b * kBlockBytes;
        const float d = fp16_to_fp32(load_u16(blk));
        const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
        std::uint16_t* out = dst + b * kBlockElems;
        for (std::size_t i = 0; i < kBlockElems; ++i) {
            out[i] = BFloat16::from_float_rne(d * static_cast<float>(qs[i])).bits;
        }
    }
}

void dequant_q6_k_row_to_bf16(const std::byte* src, std::size_t cols, std::uint16_t* dst) noexcept {
    constexpr std::size_t kBlockElems = 256;
    constexpr std::size_t kBlockBytes = 210;
    const std::size_t n_blocks = cols / kBlockElems;
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::byte* blk = src + b * kBlockBytes;
        const auto* ql = reinterpret_cast<const std::uint8_t*>(blk);
        const auto* qh = reinterpret_cast<const std::uint8_t*>(blk + 128);
        const auto* sc = reinterpret_cast<const std::int8_t*>(blk + 192);
        const float d = fp16_to_fp32(load_u16(blk + 208));

        std::uint16_t* y = dst + b * kBlockElems;
        for (int half = 0; half < 2; ++half) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[l + 0] = BFloat16::from_float_rne(d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1)).bits;
                y[l + 32] = BFloat16::from_float_rne(d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2)).bits;
                y[l + 64] = BFloat16::from_float_rne(d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3)).bits;
                y[l + 96] = BFloat16::from_float_rne(d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4)).bits;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

[[nodiscard]] bool is_supported_bf16_decode_type(gguf::Type type) noexcept {
    switch (type) {
        case gguf::Type::BF16:
        case gguf::Type::F32:
        case gguf::Type::F16:
        case gguf::Type::Q8_0:
        case gguf::Type::Q6_K: return true;
        default: return false;
    }
}

[[nodiscard]] bool is_ggml_quant(gguf::Type type) { return gguf::traits(type).block_elems > 1u; }

[[nodiscard]] DataType require_mapped_dtype(gguf::Type type, std::string_view tensor_name) {
    const auto dt = gguf_to_dtype(type);
    if (!dt.has_value()) {
        throw std::invalid_argument(
            "load_backbone_weights: unmapped DataType for tensor '" + std::string(tensor_name) + "'");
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
            "load_backbone_weights: tensor '" + std::string(tensor_name) + "' uses unsupported GGML quant " +
            std::string(gguf::type_name(type)) + " (no registered GPU kernel)");
    }
}

[[nodiscard]] ShardTensor require_tensor(const GgufSet& gguf, std::string_view name) {
    const auto found = gguf.find(name);
    if (!found.has_value() || found->info == nullptr) {
        throw LoadError(gguf.shard_paths()[0], "missing required tensor '" + std::string(name) + "'");
    }
    return *found;
}

void check_ne_1d(const GgufSet& gguf, const ShardTensor& st, std::size_t expected0) {
    if (st.info->ne.size() != 1u || st.info->ne[0] != expected0) {
        throw LoadError(
            gguf.shard_paths()[st.shard], st.info->name + ": expected 1-D ne=[" + std::to_string(expected0) + "]");
    }
}

void check_ne_2d(const GgufSet& gguf, const ShardTensor& st, std::size_t expected_cols, std::size_t expected_rows) {
    if (st.info->ne.size() != 2u || st.info->ne[0] != expected_cols || st.info->ne[1] != expected_rows) {
        throw LoadError(
            gguf.shard_paths()[st.shard],
            st.info->name + ": expected 2-D ne=[" + std::to_string(expected_cols) + ", " +
                std::to_string(expected_rows) + "]");
    }
}

[[nodiscard]] Tensor upload_bytes(Device& dev, std::span<const std::byte> src, Shape shape, DataType dtype) {
    Tensor t = create_device_tensor(std::move(shape), dtype, dev);
    if (!src.empty()) {
        copy_to_device(dev.transfer_stream(), src, t, 0);
        dev.transfer_stream().synchronize();
    }
    return t;
}

[[nodiscard]] std::vector<Tensor> load_replicated_f32(
    const GgufSet& gguf,
    std::span<Device* const> devices,
    std::string_view name,
    const Shape& shape,
    io::AlignedBuffer& io_buf) {
    const ShardTensor st = require_tensor(gguf, name);
    if (shape.rank() == 1u) {
        check_ne_1d(gguf, st, shape[0]);
    } else if (shape.rank() == 2u) {
        check_ne_2d(gguf, st, shape[1], shape[0]);
    } else {
        throw std::invalid_argument("load_replicated_f32: unsupported shape rank");
    }

    const std::span<const std::byte> raw = gguf.read(FileRange{st.shard, st.info->offset, st.info->size}, io_buf);
    std::vector<float> tmp;
    std::span<const std::byte> upload_span = raw;
    if (st.info->type != gguf::Type::F32) {
        const std::size_t rows = (shape.rank() == 1u) ? 1u : shape[0];
        const std::size_t cols = (shape.rank() == 1u) ? shape[0] : shape[1];
        tmp.resize(rows * cols);
        detail::decode_rows_to_f32(st.info->type, raw, rows, cols, tmp);
        upload_span = std::as_bytes(std::span<const float>{tmp});
    }

    std::vector<Tensor> out;
    out.reserve(devices.size());
    for (Device* dev : devices) {
        out.push_back(upload_bytes(*dev, upload_span, shape, DataType::F32));
    }
    return out;
}

[[nodiscard]] std::vector<Tensor> load_sharded_1d_f32(
    const GgufSet& gguf,
    std::span<Device* const> devices,
    std::string_view name,
    std::size_t full_len,
    std::size_t local_len,
    io::AlignedBuffer& io_buf) {
    const ShardTensor st = require_tensor(gguf, name);
    check_ne_1d(gguf, st, full_len);
    const std::span<const std::byte> raw = gguf.read(FileRange{st.shard, st.info->offset, st.info->size}, io_buf);
    std::vector<float> full_f32(full_len);
    detail::decode_rows_to_f32(st.info->type, raw, 1u, full_len, full_f32);

    std::vector<Tensor> out;
    out.reserve(devices.size());
    for (std::size_t r = 0; r < devices.size(); ++r) {
        const auto slice = std::span<const float>(full_f32.data() + r * local_len, local_len);
        out.push_back(upload_bytes(*devices[r], std::as_bytes(slice), Shape{local_len}, DataType::F32));
    }
    return out;
}

[[nodiscard]] std::vector<Tensor> load_replicated_bf16(
    const GgufSet& gguf,
    std::span<Device* const> devices,
    std::string_view name,
    std::size_t rows,
    std::size_t cols,
    io::AlignedBuffer& io_buf) {
    const ShardTensor st = require_tensor(gguf, name);
    check_ne_2d(gguf, st, cols, rows);
    require_gpu_quant_kernel(st.info->type, st.info->name);

    const std::span<const std::byte> raw = gguf.read(FileRange{st.shard, st.info->offset, st.info->size}, io_buf);
    std::vector<std::uint16_t> tmp;
    std::span<const std::byte> upload_span = raw;
    if (st.info->type != gguf::Type::BF16) {
        tmp.resize(checked_mul(rows, cols, "replicated bf16"));
        detail::decode_rows_to_bf16(st.info->type, raw, rows, cols, tmp);
        upload_span = std::as_bytes(std::span<const std::uint16_t>{tmp});
    }

    std::vector<Tensor> out;
    out.reserve(devices.size());
    for (Device* dev : devices) {
        out.push_back(upload_bytes(*dev, upload_span, Shape{rows, cols}, DataType::BF16));
    }
    return out;
}

[[nodiscard]] std::vector<Tensor> load_replicated_bf16_or_f32(
    const GgufSet& gguf,
    std::span<Device* const> devices,
    std::string_view name,
    std::size_t rows,
    std::size_t cols,
    io::AlignedBuffer& io_buf) {
    const ShardTensor st = require_tensor(gguf, name);
    check_ne_2d(gguf, st, cols, rows);
    require_gpu_quant_kernel(st.info->type, st.info->name);

    const std::span<const std::byte> raw = gguf.read(FileRange{st.shard, st.info->offset, st.info->size}, io_buf);
    DataType target_dt = DataType::BF16;
    std::vector<std::uint16_t> tmp;
    std::span<const std::byte> upload_span = raw;
    if (st.info->type == gguf::Type::F32) {
        target_dt = DataType::F32;
    } else if (st.info->type != gguf::Type::BF16) {
        tmp.resize(checked_mul(rows, cols, "replicated bf16/f32"));
        detail::decode_rows_to_bf16(st.info->type, raw, rows, cols, tmp);
        upload_span = std::as_bytes(std::span<const std::uint16_t>{tmp});
    }

    std::vector<Tensor> out;
    out.reserve(devices.size());
    for (Device* dev : devices) {
        out.push_back(upload_bytes(*dev, upload_span, Shape{rows, cols}, target_dt));
    }
    return out;
}

[[nodiscard]] DenseMatrixWeight upload_fp8_result(Device& dev, const detail::Fp8RepackResult& repacked) {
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

[[nodiscard]] std::vector<DenseMatrixWeight> load_col_parallel_matrix(
    const GgufSet& gguf,
    std::span<Device* const> devices,
    std::string_view name,
    std::size_t rows_full,
    std::size_t cols,
    bool allow_fp8_repack,
    const WeightLoadConfig& cfg,
    Fp8RepackStats& stats,
    io::AlignedBuffer& io_buf) {
    const ShardTensor st = require_tensor(gguf, name);
    check_ne_2d(gguf, st, cols, rows_full);
    require_gpu_quant_kernel(st.info->type, st.info->name);

    const std::size_t ws = devices.size();
    if (rows_full % ws != 0u) {
        throw std::invalid_argument(
            "load_col_parallel_matrix: rows=" + std::to_string(rows_full) + " not divisible by world_size");
    }
    const std::size_t rows_local = rows_full / ws;
    const std::size_t row_bytes = detail::gguf_row_bytes(st.info->type, cols);
    const std::size_t slice_bytes = checked_mul(rows_local, row_bytes, "col-parallel slice bytes");

    std::vector<DenseMatrixWeight> out(ws);
    if (allow_fp8_repack && cfg.enable_fp8_repack && st.info->type == gguf::Type::BF16) {
        ++stats.attempted_matrices;
        std::vector<detail::Fp8RepackResult> repacks(ws);
        bool all_exact = true;
        for (std::size_t r = 0; r < ws; ++r) {
            const std::span<const std::byte> raw =
                gguf.read(FileRange{st.shard, st.info->offset + r * slice_bytes, slice_bytes}, io_buf);
            std::vector<std::uint16_t> bf16(rows_local * cols);
            std::memcpy(bf16.data(), raw.data(), slice_bytes);
            repacks[r] = detail::repack_bf16_to_fp8(bf16, rows_local, cols);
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
        const std::span<const std::byte> raw =
            gguf.read(FileRange{st.shard, st.info->offset + r * slice_bytes, slice_bytes}, io_buf);
        std::span<const std::byte> upload_span = raw;
        if (!ggml && st.info->type != gguf::Type::BF16) {
            tmp.resize(rows_local * cols);
            detail::decode_rows_to_bf16(st.info->type, raw, rows_local, cols, tmp);
            upload_span = std::as_bytes(std::span<const std::uint16_t>{tmp});
        }
        out[r].kind = target_kind;
        out[r].raw = upload_bytes(*devices[r], upload_span, Shape{rows_local, cols}, target_dt);
    }
    return out;
}

[[nodiscard]] std::vector<DenseMatrixWeight> load_row_parallel_matrix(
    const GgufSet& gguf,
    std::span<Device* const> devices,
    std::string_view name,
    std::size_t rows,
    std::size_t cols_full,
    bool allow_fp8_repack,
    const WeightLoadConfig& cfg,
    Fp8RepackStats& stats,
    io::AlignedBuffer& io_buf) {
    const ShardTensor st = require_tensor(gguf, name);
    check_ne_2d(gguf, st, cols_full, rows);
    require_gpu_quant_kernel(st.info->type, st.info->name);

    const std::size_t ws = devices.size();
    if (cols_full % ws != 0u) {
        throw std::invalid_argument(
            "load_row_parallel_matrix: cols=" + std::to_string(cols_full) + " not divisible by world_size");
    }
    const std::size_t cols_local = cols_full / ws;
    const std::span<const std::byte> full_raw = gguf.read(FileRange{st.shard, st.info->offset, st.info->size}, io_buf);

    std::vector<DenseMatrixWeight> out(ws);
    if (allow_fp8_repack && cfg.enable_fp8_repack && st.info->type == gguf::Type::BF16) {
        ++stats.attempted_matrices;
        std::vector<std::vector<std::byte>> slices(ws);
        std::vector<detail::Fp8RepackResult> repacks(ws);
        bool all_exact = true;
        for (std::size_t r = 0; r < ws; ++r) {
            if (ws == 1u) {
                slices[r].assign(full_raw.begin(), full_raw.end());
            } else {
                slices[r] = detail::slice_row_parallel_bytes(
                    gguf::Type::BF16, full_raw, rows, cols_full, r * cols_local, cols_local);
            }
            std::vector<std::uint16_t> bf16(rows * cols_local);
            std::memcpy(bf16.data(), slices[r].data(), slices[r].size());
            repacks[r] = detail::repack_bf16_to_fp8(bf16, rows, cols_local);
            if (!repacks[r].exact) {
                all_exact = false;
                break;
            }
        }
        if (all_exact) {
            std::size_t saved = 0;
            const std::size_t bf16_slice_bytes = checked_mul(rows, cols_local, "bf16 row-parallel") * 2u;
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
                const auto sliced = detail::slice_row_parallel_bytes(
                    st.info->type, full_raw, rows, cols_full, r * cols_local, cols_local);
                out[r].raw = upload_bytes(*devices[r], sliced, Shape{rows, cols_local}, dt);
            }
        }
        return out;
    }

    std::vector<std::uint16_t> full_bf16;
    std::span<const std::byte> bf16_bytes = full_raw;
    if (st.info->type != gguf::Type::BF16) {
        full_bf16.resize(checked_mul(rows, cols_full, "row-parallel bf16 decode"));
        detail::decode_rows_to_bf16(st.info->type, full_raw, rows, cols_full, full_bf16);
        bf16_bytes = std::as_bytes(std::span<const std::uint16_t>{full_bf16});
    }
    for (std::size_t r = 0; r < ws; ++r) {
        out[r].kind = DenseMatrixWeight::Kind::Bf16;
        if (ws == 1u) {
            out[r].raw = upload_bytes(*devices[r], bf16_bytes, Shape{rows, cols_local}, DataType::BF16);
        } else {
            const auto sliced = detail::slice_row_parallel_bytes(
                gguf::Type::BF16, bf16_bytes, rows, cols_full, r * cols_local, cols_local);
            out[r].raw = upload_bytes(*devices[r], sliced, Shape{rows, cols_local}, DataType::BF16);
        }
    }
    return out;
}

[[nodiscard]] std::vector<DenseMatrixWeight> load_replicated_dense_matrix(
    const GgufSet& gguf,
    std::span<Device* const> devices,
    const ShardTensor& st,
    std::size_t rows,
    std::size_t cols,
    bool allow_fp8_repack,
    const WeightLoadConfig& cfg,
    Fp8RepackStats& stats,
    io::AlignedBuffer& io_buf) {
    check_ne_2d(gguf, st, cols, rows);
    require_gpu_quant_kernel(st.info->type, st.info->name);

    const std::size_t ws = devices.size();
    const std::span<const std::byte> raw = gguf.read(FileRange{st.shard, st.info->offset, st.info->size}, io_buf);

    std::vector<DenseMatrixWeight> out(ws);
    if (allow_fp8_repack && cfg.enable_fp8_repack && st.info->type == gguf::Type::BF16) {
        ++stats.attempted_matrices;
        std::vector<std::uint16_t> bf16(checked_mul(rows, cols, "replicated fp8 repack"));
        std::memcpy(bf16.data(), raw.data(), raw.size());
        const auto repacked = detail::repack_bf16_to_fp8(bf16, rows, cols);
        if (repacked.exact) {
            std::size_t saved = 0;
            for (std::size_t r = 0; r < ws; ++r) {
                out[r] = upload_fp8_result(*devices[r], repacked);
                const std::size_t fp8_bytes = out[r].byte_size();
                if (raw.size() > fp8_bytes) {
                    saved += raw.size() - fp8_bytes;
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
    std::span<const std::byte> upload_span = raw;
    if (!ggml && st.info->type != gguf::Type::BF16) {
        tmp.resize(checked_mul(rows, cols, "replicated dense decode"));
        detail::decode_rows_to_bf16(st.info->type, raw, rows, cols, tmp);
        upload_span = std::as_bytes(std::span<const std::uint16_t>{tmp});
    }
    for (std::size_t r = 0; r < ws; ++r) {
        out[r].kind = target_kind;
        out[r].raw = upload_bytes(*devices[r], upload_span, Shape{rows, cols}, target_dt);
    }
    return out;
}

[[nodiscard]] std::vector<Tensor> load_wo_a_sharded_bf16(
    const GgufSet& gguf,
    std::span<Device* const> devices,
    std::string_view name,
    const detail::Tp4Geometry& geom,
    std::size_t o_groups_full,
    io::AlignedBuffer& io_buf) {
    const ShardTensor st = require_tensor(gguf, name);
    const std::size_t total_rows = checked_mul(o_groups_full, geom.o_lora_rank, "wo_a total rows");
    const bool ok_2d =
        (st.info->ne.size() == 2u && st.info->ne[0] == geom.wo_a_group_in && st.info->ne[1] == total_rows);
    const bool ok_3d =
        (st.info->ne.size() == 3u && st.info->ne[0] == geom.wo_a_group_in && st.info->ne[1] == geom.o_lora_rank &&
         st.info->ne[2] == o_groups_full);
    if (!ok_2d && !ok_3d) {
        throw LoadError(
            gguf.shard_paths()[st.shard],
            st.info->name + ": expected 2-D [group_in, o_groups*o_lora] or 3-D [group_in, o_lora, o_groups]");
    }
    require_gpu_quant_kernel(st.info->type, st.info->name);

    const std::size_t local_rows = checked_mul(geom.o_groups_local, geom.o_lora_rank, "wo_a local rows");
    const std::size_t row_bytes = detail::gguf_row_bytes(st.info->type, geom.wo_a_group_in);
    const std::size_t slice_bytes = checked_mul(local_rows, row_bytes, "wo_a slice bytes");

    std::vector<Tensor> out;
    out.reserve(devices.size());
    std::vector<std::uint16_t> bf16_buf;
    for (std::size_t r = 0; r < devices.size(); ++r) {
        const std::span<const std::byte> raw =
            gguf.read(FileRange{st.shard, st.info->offset + r * slice_bytes, slice_bytes}, io_buf);
        std::span<const std::byte> upload_span = raw;
        if (st.info->type != gguf::Type::BF16) {
            bf16_buf.resize(checked_mul(local_rows, geom.wo_a_group_in, "wo_a bf16 upcast"));
            detail::decode_rows_to_bf16(st.info->type, raw, local_rows, geom.wo_a_group_in, bf16_buf);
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

[[nodiscard]] int resolve_index_n_heads(const GgufSet& gguf, const ModelArgs& args) {
    const auto& meta = gguf.metadata();
    if (const auto info = meta.value_info("deepseek41.attention.indexer.head_count"); info && !info->array) {
        if (info->type == gguf::ValueType::UINT32) {
            return static_cast<int>(meta.get<std::uint32_t>("deepseek41.attention.indexer.head_count"));
        }
        if (info->type == gguf::ValueType::INT32) {
            return meta.get<std::int32_t>("deepseek41.attention.indexer.head_count");
        }
    }
    if (!args.index_source_layers.empty()) {
        const std::string proj_name =
            "blk." + std::to_string(args.index_source_layers.front()) + ".indexer.proj.weight";
        const ShardTensor st = require_tensor(gguf, proj_name);
        if (st.info->ne.size() != 2u || st.info->ne[1] == 0u) {
            throw LoadError(gguf.shard_paths()[st.shard], proj_name + ": invalid 2-D shape");
        }
        return static_cast<int>(st.info->ne[1]);
    }
    return 0;
}

[[nodiscard]] bool validate_engram_availability(
    const GgufSet& gguf, const ModelArgs& args, const WeightLoadConfig& cfg) {
    if (args.engram_layer_ids.empty()) {
        return false;
    }
    if (gguf.has_engram_file()) {
        (void)gguf.engram_tables();
        return true;
    }
    if (cfg.engram_file.has_value()) {
        const GgufSet probe(
            gguf.shard_paths()[0], GgufSetOptions{.engram_file = cfg.engram_file, .allow_missing_engram_shard = true});
        (void)probe.engram_tables();
        return true;
    }
    (void)gguf.engram_tables();
    return false;
}

}  // namespace

bool DenseMatrixWeight::empty() const noexcept { return (kind == Kind::Fp8) ? !fp8.codes.buffer() : !raw.buffer(); }

DataType DenseMatrixWeight::dtype() const { return (kind == Kind::Fp8) ? fp8.codes.dtype() : raw.dtype(); }

const Shape& DenseMatrixWeight::shape() const { return (kind == Kind::Fp8) ? fp8.codes.shape() : raw.shape(); }

Device* DenseMatrixWeight::device() const {
    const Tensor& t = (kind == Kind::Fp8) ? fp8.codes : raw;
    return t.buffer() ? &t.device() : nullptr;
}

std::size_t DenseMatrixWeight::byte_size() const noexcept {
    if (kind == Kind::Fp8) {
        return fp8.codes.byte_size() + fp8.scales.byte_size();
    }
    return raw.byte_size();
}

ExpertSlot ExpertSlotTable::lookup(int layer, int expert) const {
    if (layer < 0 || layer >= num_layers || expert < 0 || expert >= num_experts) {
        throw std::out_of_range("ExpertSlotTable::lookup: layer or expert index out of range");
    }
    const std::size_t idx =
        static_cast<std::size_t>(layer) * static_cast<std::size_t>(num_experts) + static_cast<std::size_t>(expert);
    return map.at(idx);
}

std::size_t ExpertSlotTable::resident_bytes(int rank) const {
    if (rank < 0 || rank >= world_size || static_cast<std::size_t>(rank) >= pools.size()) {
        throw std::out_of_range("ExpertSlotTable::resident_bytes: rank out of range");
    }
    std::size_t total = 0;
    const auto& rank_pools = pools[static_cast<std::size_t>(rank)];
    for (std::size_t l = 0; l < rank_pools.size(); ++l) {
        const auto& pool = rank_pools[l];
        if (pool.w1.buffer() || pool.w3.buffer() || pool.w2.buffer()) {
            total += pool.w1.byte_size() + pool.w3.byte_size() + pool.w2.byte_size();
        } else if (l < layer_formats.size()) {
            const auto& sb = layer_formats[l].matrix_slice_bytes;
            total += pool.expert_ids.size() * (sb[0] + sb[1] + sb[2]);
        }
    }
    return total;
}

TokenEmbedding TokenEmbedding::from_raw(
    gguf::Type type, std::int32_t vocab_size, std::size_t dim, std::vector<std::byte> raw_bytes) {
    if (!is_supported_bf16_decode_type(type)) {
        throw std::invalid_argument(
            "TokenEmbedding::from_raw: unsupported dtype " + std::string(gguf::type_name(type)));
    }
    if (vocab_size <= 0 || dim == 0u) {
        throw std::invalid_argument("TokenEmbedding::from_raw: vocab_size and dim must be positive");
    }
    const std::size_t row_bytes = detail::gguf_row_bytes(type, dim);
    const std::size_t expected_bytes =
        checked_mul(static_cast<std::size_t>(vocab_size), row_bytes, "TokenEmbedding raw size");
    if (raw_bytes.size() != expected_bytes) {
        throw std::invalid_argument(
            "TokenEmbedding::from_raw: byte size " + std::to_string(raw_bytes.size()) + " does not match expected " +
            std::to_string(expected_bytes));
    }
    TokenEmbedding emb;
    emb.type_ = type;
    emb.vocab_size_ = vocab_size;
    emb.dim_ = dim;
    emb.row_bytes_ = row_bytes;
    emb.raw_ = std::move(raw_bytes);
    return emb;
}

void TokenEmbedding::gather_bf16(std::span<const std::int32_t> token_ids, std::span<std::uint16_t> out_bf16) const {
    if (dim_ == 0u || vocab_size_ <= 0) {
        if (!token_ids.empty()) {
            throw std::out_of_range("TokenEmbedding::gather_bf16: embedding table is empty");
        }
        return;
    }
    const std::size_t expected_out = checked_mul(token_ids.size(), dim_, "TokenEmbedding gather output");
    if (out_bf16.size() != expected_out) {
        throw std::invalid_argument(
            "TokenEmbedding::gather_bf16: output span size " + std::to_string(out_bf16.size()) +
            " != " + std::to_string(expected_out));
    }
    for (std::size_t r = 0; r < token_ids.size(); ++r) {
        const std::int32_t tid = token_ids[r];
        if (tid < 0 || tid >= vocab_size_) {
            throw std::out_of_range(
                "TokenEmbedding::gather_bf16: token_id " + std::to_string(tid) + " out of range [0, " +
                std::to_string(vocab_size_) + ")");
        }
        const std::span<const std::byte> src_row(raw_.data() + static_cast<std::size_t>(tid) * row_bytes_, row_bytes_);
        detail::decode_rows_to_bf16(type_, src_row, 1u, dim_, out_bf16.subspan(r * dim_, dim_));
    }
}

namespace detail {

void validate_weight_load_config(std::span<Device* const> devices, const WeightLoadConfig& cfg) {
    if (cfg.world_size != 1 && cfg.world_size != 4) {
        throw std::invalid_argument(
            "load_backbone_weights: unsupported world_size=" + std::to_string(cfg.world_size) + " (expected 1 or 4)");
    }
    if (devices.size() != static_cast<std::size_t>(cfg.world_size)) {
        throw std::invalid_argument(
            "load_backbone_weights: devices.size()=" + std::to_string(devices.size()) +
            " does not match world_size=" + std::to_string(cfg.world_size));
    }
    for (std::size_t i = 0; i < devices.size(); ++i) {
        if (devices[i] == nullptr) {
            throw std::invalid_argument("load_backbone_weights: devices[" + std::to_string(i) + "] must be non-null");
        }
        for (std::size_t j = i + 1; j < devices.size(); ++j) {
            if (devices[i] == devices[j]) {
                throw std::invalid_argument(
                    "load_backbone_weights: duplicate Device* at ranks " + std::to_string(i) + " and " +
                    std::to_string(j));
            }
        }
    }
}

Tp4Geometry compute_tp4_geometry(const ModelArgs& args, int world_size) {
    if (world_size != 1 && world_size != 4) {
        throw std::invalid_argument("compute_tp4_geometry: world_size must be 1 or 4");
    }
    auto require_pos = [](int val, const char* name) {
        if (val <= 0) {
            throw std::invalid_argument(std::string("compute_tp4_geometry: ") + name + " must be > 0");
        }
    };
    auto require_div = [](int val, int div, const char* name) {
        if (val <= 0 || val % div != 0) {
            throw std::invalid_argument(
                std::string("compute_tp4_geometry: ") + name + "=" + std::to_string(val) + " must be divisible by " +
                std::to_string(div));
        }
    };

    require_pos(args.dim, "dim");
    require_pos(args.n_layers, "n_layers");
    require_pos(args.head_dim, "head_dim");
    require_pos(args.q_lora_rank, "q_lora_rank");
    require_pos(args.o_lora_rank, "o_lora_rank");
    require_pos(args.n_routed_experts, "n_routed_experts");
    require_pos(args.hc_mult, "hc_mult");

    require_div(args.n_heads, world_size, "n_heads");
    require_div(args.o_groups, world_size, "o_groups");
    require_div(args.n_heads, args.o_groups, "n_heads / o_groups");
    require_div(args.moe_inter_dim, world_size, "moe_inter_dim");
    require_div(args.vocab_size, world_size, "vocab_size");

    const auto n_heads_local = static_cast<std::size_t>(args.n_heads / world_size);
    const auto o_groups_local = static_cast<std::size_t>(args.o_groups / world_size);
    const auto head_dim = static_cast<std::size_t>(args.head_dim);
    const auto o_lora = static_cast<std::size_t>(args.o_lora_rank);
    return Tp4Geometry{
        .world_size = world_size,
        .dim = static_cast<std::size_t>(args.dim),
        .n_heads_local = n_heads_local,
        .wq_b_rows_local = checked_mul(n_heads_local, head_dim, "wq_b_rows_local"),
        .attn_sink_local = n_heads_local,
        .o_groups_local = o_groups_local,
        .wo_a_group_in = checked_mul(static_cast<std::size_t>(args.n_heads / args.o_groups), head_dim, "wo_a_group_in"),
        .o_lora_rank = o_lora,
        .wo_b_k_local = checked_mul(o_groups_local, o_lora, "wo_b_k_local"),
        .shared_inter_local = static_cast<std::size_t>(args.moe_inter_dim / world_size),
        .vocab_local = static_cast<std::size_t>(args.vocab_size / world_size),
    };
}

ExpertSlotTable plan_expert_slots(
    int num_layers,
    int num_experts,
    int world_size,
    std::span<const LayerExpertFormat> layer_formats,
    std::span<const std::size_t> rank_budgets) {
    if (world_size != 1 && world_size != 4) {
        throw std::invalid_argument("plan_expert_slots: world_size must be 1 or 4");
    }
    if (num_layers < 0 || num_experts < 0) {
        throw std::invalid_argument("plan_expert_slots: num_layers and num_experts must be >= 0");
    }
    if (layer_formats.size() != static_cast<std::size_t>(num_layers)) {
        throw std::invalid_argument("plan_expert_slots: layer_formats.size() != num_layers");
    }
    if (rank_budgets.size() != static_cast<std::size_t>(world_size)) {
        throw std::invalid_argument("plan_expert_slots: rank_budgets.size() != world_size");
    }

    ExpertSlotTable tbl;
    tbl.num_layers = num_layers;
    tbl.num_experts = num_experts;
    tbl.world_size = world_size;
    tbl.layer_formats.assign(layer_formats.begin(), layer_formats.end());
    tbl.map.assign(
        checked_mul(static_cast<std::size_t>(num_layers), static_cast<std::size_t>(num_experts), "expert slot map"),
        ExpertSlot{-1, -1});
    tbl.pools.resize(static_cast<std::size_t>(world_size));
    for (auto& rank_pools : tbl.pools) {
        rank_pools.resize(static_cast<std::size_t>(num_layers));
    }

    std::vector<std::size_t> used(static_cast<std::size_t>(world_size), 0u);
    for (int e = 0; e < num_experts; ++e) {
        for (int l = 0; l < num_layers; ++l) {
            const auto& sb = tbl.layer_formats[static_cast<std::size_t>(l)].matrix_slice_bytes;
            const std::size_t expert_bytes =
                checked_add(checked_add(sb[0], sb[1], "expert bytes"), sb[2], "expert bytes");
            const int pref = (e + l) % world_size;
            for (int off = 0; off < world_size; ++off) {
                const int r = (pref + off) % world_size;
                const auto ru = static_cast<std::size_t>(r);
                if (expert_bytes <= rank_budgets[ru] && used[ru] <= rank_budgets[ru] - expert_bytes) {
                    auto& ids = tbl.pools[ru][static_cast<std::size_t>(l)].expert_ids;
                    const auto slot = static_cast<std::int32_t>(ids.size());
                    ids.push_back(e);
                    tbl.map
                        [static_cast<std::size_t>(l) * static_cast<std::size_t>(num_experts) +
                         static_cast<std::size_t>(e)] = ExpertSlot{static_cast<std::int8_t>(r), slot};
                    used[ru] += expert_bytes;
                    break;
                }
            }
        }
    }
    return tbl;
}

std::size_t gguf_row_bytes(gguf::Type type, std::size_t cols) {
    const gguf::TypeTraits tr = gguf::traits(type);
    if (cols % tr.block_elems != 0u) {
        throw std::invalid_argument(
            "gguf_row_bytes: cols=" + std::to_string(cols) + " is not divisible by block_elems=" +
            std::to_string(tr.block_elems) + " for " + std::string(gguf::type_name(type)));
    }
    return checked_mul(cols / tr.block_elems, tr.block_bytes, "gguf_row_bytes");
}

void decode_rows_to_bf16(
    gguf::Type type,
    std::span<const std::byte> src,
    std::size_t rows,
    std::size_t cols,
    std::span<std::uint16_t> dst_bf16) {
    if (!is_supported_bf16_decode_type(type)) {
        throw std::invalid_argument("decode_rows_to_bf16: unsupported gguf type " + std::string(gguf::type_name(type)));
    }
    const std::size_t row_bytes = gguf_row_bytes(type, cols);
    const std::size_t expected_src = checked_mul(rows, row_bytes, "decode_rows_to_bf16 src");
    const std::size_t expected_dst = checked_mul(rows, cols, "decode_rows_to_bf16 dst");
    if (src.size() != expected_src) {
        throw std::invalid_argument(
            "decode_rows_to_bf16: src bytes " + std::to_string(src.size()) + " != expected " +
            std::to_string(expected_src));
    }
    if (dst_bf16.size() != expected_dst) {
        throw std::invalid_argument(
            "decode_rows_to_bf16: dst elems " + std::to_string(dst_bf16.size()) + " != expected " +
            std::to_string(expected_dst));
    }
    if (rows == 0u || cols == 0u) {
        return;
    }

    switch (type) {
        case gguf::Type::BF16: std::memcpy(dst_bf16.data(), src.data(), expected_src); return;
        case gguf::Type::F32:
            for (std::size_t i = 0; i < expected_dst; ++i) {
                dst_bf16[i] = BFloat16::from_float_rne(load_f32(src.data() + i * sizeof(float))).bits;
            }
            return;
        case gguf::Type::F16:
            for (std::size_t i = 0; i < expected_dst; ++i) {
                dst_bf16[i] = BFloat16::from_float_rne(fp16_to_fp32(load_u16(src.data() + i * 2u))).bits;
            }
            return;
        case gguf::Type::Q8_0:
            for (std::size_t r = 0; r < rows; ++r) {
                dequant_q8_0_row_to_bf16(src.data() + r * row_bytes, cols, dst_bf16.data() + r * cols);
            }
            return;
        case gguf::Type::Q6_K:
            for (std::size_t r = 0; r < rows; ++r) {
                dequant_q6_k_row_to_bf16(src.data() + r * row_bytes, cols, dst_bf16.data() + r * cols);
            }
            return;
        default:
            throw std::invalid_argument(
                "decode_rows_to_bf16: unsupported gguf type " + std::string(gguf::type_name(type)));
    }
}

void decode_rows_to_f32(
    gguf::Type type, std::span<const std::byte> src, std::size_t rows, std::size_t cols, std::span<float> dst_f32) {
    if (type != gguf::Type::F32 && type != gguf::Type::BF16 && type != gguf::Type::F16) {
        throw std::invalid_argument("decode_rows_to_f32: unsupported gguf type " + std::string(gguf::type_name(type)));
    }
    const std::size_t row_bytes = gguf_row_bytes(type, cols);
    const std::size_t expected_src = checked_mul(rows, row_bytes, "decode_rows_to_f32 src");
    const std::size_t expected_dst = checked_mul(rows, cols, "decode_rows_to_f32 dst");
    if (src.size() != expected_src || dst_f32.size() != expected_dst) {
        throw std::invalid_argument("decode_rows_to_f32: buffer size mismatch");
    }
    if (rows == 0u || cols == 0u) {
        return;
    }
    switch (type) {
        case gguf::Type::F32: std::memcpy(dst_f32.data(), src.data(), expected_src); return;
        case gguf::Type::BF16:
            for (std::size_t i = 0; i < expected_dst; ++i) {
                dst_f32[i] = BFloat16{load_u16(src.data() + i * 2u)}.to_float();
            }
            return;
        case gguf::Type::F16:
            for (std::size_t i = 0; i < expected_dst; ++i) {
                dst_f32[i] = fp16_to_fp32(load_u16(src.data() + i * 2u));
            }
            return;
        default: throw std::invalid_argument("decode_rows_to_f32: unsupported gguf type");
    }
}

std::vector<std::byte> slice_row_parallel_bytes(
    gguf::Type type,
    std::span<const std::byte> full_src,
    std::size_t n_rows,
    std::size_t k_full,
    std::size_t k_offset,
    std::size_t k_local) {
    if (k_offset > k_full || k_local > k_full - k_offset) {
        throw std::invalid_argument("slice_row_parallel_bytes: column range exceeds k_full");
    }
    const std::size_t full_row_bytes = gguf_row_bytes(type, k_full);
    const std::size_t col_byte_offset = gguf_row_bytes(type, k_offset);
    const std::size_t local_row_bytes = gguf_row_bytes(type, k_local);
    const std::size_t expected_src = checked_mul(n_rows, full_row_bytes, "slice_row_parallel_bytes src");
    if (full_src.size() != expected_src) {
        throw std::invalid_argument(
            "slice_row_parallel_bytes: src bytes " + std::to_string(full_src.size()) + " != expected " +
            std::to_string(expected_src));
    }
    std::vector<std::byte> out(checked_mul(n_rows, local_row_bytes, "slice_row_parallel_bytes out"));
    for (std::size_t r = 0; r < n_rows; ++r) {
        std::memcpy(
            out.data() + r * local_row_bytes, full_src.data() + r * full_row_bytes + col_byte_offset, local_row_bytes);
    }
    return out;
}

}  // namespace detail

BackboneWeights load_backbone_weights(const GgufSet& gguf, std::vector<Device*> devices, const WeightLoadConfig& cfg) {
    detail::validate_weight_load_config(devices, cfg);
    ops::register_builtin_gpu_quant_kernels();

    const ModelArgs args = ModelArgs::from_gguf(gguf.metadata());
    if (gguf.layers() != args.n_layers || gguf.experts() != args.n_routed_experts ||
        gguf.hidden_size() != static_cast<std::uint64_t>(args.dim) ||
        gguf.intermediate_size() != static_cast<std::uint64_t>(args.moe_inter_dim)) {
        throw std::invalid_argument("load_backbone_weights: GgufSet dimensions do not match ModelArgs");
    }

    const detail::Tp4Geometry geom = detail::compute_tp4_geometry(args, cfg.world_size);
    const int index_n_heads = resolve_index_n_heads(gguf, args);
    const bool external_engram = validate_engram_availability(gguf, args, cfg);

    // Enable P2P access across all distinct rank pairs where supported.
    for (std::size_t i = 0; i < devices.size(); ++i) {
        for (std::size_t j = 0; j < devices.size(); ++j) {
            if (i != j) {
                (void)devices[i]->enable_peer_access(*devices[j]);
            }
        }
    }

    // Validate routed-expert GGML formats upfront via QuantFormatRegistry.
    std::vector<LayerExpertFormat> layer_formats(static_cast<std::size_t>(args.n_layers));
    const std::array<Matrix, 3> mats{Matrix::gate, Matrix::up, Matrix::down};
    const std::array<const char*, 3> mnames{"gate", "up", "down"};
    for (int l = 0; l < args.n_layers; ++l) {
        auto& fmt = layer_formats[static_cast<std::size_t>(l)];
        for (std::size_t m = 0; m < 3u; ++m) {
            const gguf::Type etype = gguf.expert_type(l, mats[m]);
            const std::string tname = "blk." + std::to_string(l) + ".ffn_" + mnames[m] + "_exps.weight";
            require_gpu_quant_kernel(etype, tname);
            const auto dt = gguf_to_dtype(etype);
            if (!dt.has_value()) {
                throw std::invalid_argument("load_backbone_weights: unmapped DataType for " + tname);
            }
            const auto desc = gguf.expert_descriptor(l, mats[m]);
            const std::uint64_t k =
                (m == 2u) ? static_cast<std::uint64_t>(args.moe_inter_dim) : static_cast<std::uint64_t>(args.dim);
            const std::uint64_t n =
                (m == 2u) ? static_cast<std::uint64_t>(args.dim) : static_cast<std::uint64_t>(args.moe_inter_dim);
            fmt.matrix_dtypes[m] = *dt;
            fmt.matrix_slice_bytes[m] = static_cast<std::size_t>(desc.slice_bytes(k, n));
        }
    }

    BackboneWeights bw;
    bw.args = args;
    bw.world_size = cfg.world_size;
    bw.external_engram = external_engram;

    io::AlignedBuffer io_buf;

    // 1. Host-only TokenEmbedding (zero VRAM).
    {
        const ShardTensor st = require_tensor(gguf, "token_embd.weight");
        check_ne_2d(gguf, st, static_cast<std::size_t>(args.dim), static_cast<std::size_t>(args.vocab_size));
        require_gpu_quant_kernel(st.info->type, st.info->name);
        const std::span<const std::byte> raw = gguf.read(FileRange{st.shard, st.info->offset, st.info->size}, io_buf);
        std::vector<std::byte> host_bytes(raw.begin(), raw.end());
        bw.embed = TokenEmbedding::from_raw(
            st.info->type, args.vocab_size, static_cast<std::size_t>(args.dim), std::move(host_bytes));
    }

    const std::size_t ws = devices.size();
    bw.ranks.resize(ws);
    for (std::size_t r = 0; r < ws; ++r) {
        bw.ranks[r].rank = static_cast<int>(r);
        bw.ranks[r].device = devices[r];
        bw.ranks[r].vocab_offset = static_cast<std::int32_t>(r * geom.vocab_local);
        bw.ranks[r].vocab_local = static_cast<std::int32_t>(geom.vocab_local);
        bw.ranks[r].index_n_heads = index_n_heads;
        bw.ranks[r].layers.resize(static_cast<std::size_t>(args.n_layers));
    }

    // 2. Global output_norm and col-parallel output.weight (LM head).
    {
        auto norms = load_replicated_f32(gguf, devices, "output_norm.weight", Shape{geom.dim}, io_buf);
        auto heads = load_col_parallel_matrix(
            gguf,
            devices,
            "output.weight",
            static_cast<std::size_t>(args.vocab_size),
            geom.dim,
            false,
            cfg,
            bw.fp8_repack_stats,
            io_buf);
        for (std::size_t r = 0; r < ws; ++r) {
            bw.ranks[r].output_norm = std::move(norms[r]);
            bw.ranks[r].output_weight = std::move(heads[r]);
        }
    }

    const std::unordered_set<int> kv_sources(args.kv_source_layers.begin(), args.kv_source_layers.end());
    const std::unordered_set<int> idx_sources(args.index_source_layers.begin(), args.index_source_layers.end());
    const std::unordered_set<int> engram_layers(args.engram_layer_ids.begin(), args.engram_layer_ids.end());

    const auto q_lora = static_cast<std::size_t>(args.q_lora_rank);
    const auto head_dim = static_cast<std::size_t>(args.head_dim);
    const auto o_groups_full = static_cast<std::size_t>(args.o_groups);
    const auto wo_b_k_full = checked_mul(o_groups_full, geom.o_lora_rank, "wo_b_k_full");
    const auto hc_mult = static_cast<std::size_t>(args.hc_mult);
    const auto hc_mix_dim = hc_mult * (hc_mult + 2u);
    const auto hc_flat_k = checked_mul(hc_mult, geom.dim, "hc_flat_k");
    const auto idx_head_dim = static_cast<std::size_t>(args.index_head_dim);
    const auto idx_heads = static_cast<std::size_t>(index_n_heads);
    const auto n_experts = static_cast<std::size_t>(args.n_routed_experts);
    const auto moe_inter = static_cast<std::size_t>(args.moe_inter_dim);

    // 3. Per-layer dense/attn/compressor/indexer/mHC/engram-proj/router/shared weights.
    for (int l = 0; l < args.n_layers; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        const std::string p = "blk." + std::to_string(l) + ".";

        auto attn_norm = load_replicated_f32(gguf, devices, p + "attn_norm.weight", Shape{geom.dim}, io_buf);
        auto q_a_norm = load_replicated_f32(gguf, devices, p + "attn_q_a_norm.weight", Shape{q_lora}, io_buf);
        auto kv_a_norm = load_replicated_f32(gguf, devices, p + "attn_kv_a_norm.weight", Shape{head_dim}, io_buf);
        auto ffn_norm = load_replicated_f32(gguf, devices, p + "ffn_norm.weight", Shape{geom.dim}, io_buf);

        auto attn_sink = load_sharded_1d_f32(
            gguf,
            devices,
            p + "attn_sinks.weight",
            static_cast<std::size_t>(args.n_heads),
            geom.attn_sink_local,
            io_buf);
        auto wq_a = load_replicated_bf16(gguf, devices, p + "attn_q_a.weight", q_lora, geom.dim, io_buf);
        auto wq_b = load_col_parallel_matrix(
            gguf,
            devices,
            p + "attn_q_b.weight",
            static_cast<std::size_t>(args.n_heads) * head_dim,
            q_lora,
            true,
            cfg,
            bw.fp8_repack_stats,
            io_buf);
        auto wkv = load_replicated_bf16(gguf, devices, p + "attn_kv.weight", head_dim, geom.dim, io_buf);
        auto wo_a = load_wo_a_sharded_bf16(gguf, devices, p + "attn_output_a.weight", geom, o_groups_full, io_buf);
        auto wo_b = load_row_parallel_matrix(
            gguf, devices, p + "attn_output_b.weight", geom.dim, wo_b_k_full, true, cfg, bw.fp8_repack_stats, io_buf);

        for (std::size_t r = 0; r < ws; ++r) {
            auto& lw = bw.ranks[r].layers[lu];
            lw.attn_norm = std::move(attn_norm[r]);
            lw.attn_q_a_norm = std::move(q_a_norm[r]);
            lw.attn_kv_a_norm = std::move(kv_a_norm[r]);
            lw.ffn_norm = std::move(ffn_norm[r]);
            lw.attn_sink = std::move(attn_sink[r]);
            lw.attn_wq_a = std::move(wq_a[r]);
            lw.attn_wq_b = std::move(wq_b[r]);
            lw.attn_wkv = std::move(wkv[r]);
            lw.attn_wo_a = std::move(wo_a[r]);
            lw.attn_wo_b = std::move(wo_b[r]);
        }

        if (kv_sources.contains(l)) {
            auto comp_norm =
                load_replicated_f32(gguf, devices, p + "attn_compressor_norm.weight", Shape{head_dim}, io_buf);
            auto comp_wkv =
                load_replicated_bf16(gguf, devices, p + "attn_compressor_kv.weight", head_dim, geom.dim, io_buf);
            std::vector<Tensor> comp_wgate;
            if (args.compress_ratios[lu] > 1) {
                comp_wgate =
                    load_replicated_bf16(gguf, devices, p + "attn_compressor_gate.weight", head_dim, geom.dim, io_buf);
            }
            auto idx_wk =
                load_replicated_bf16(gguf, devices, p + "indexer.attn_k.weight", idx_head_dim, head_dim, io_buf);
            auto idx_k_norm =
                load_replicated_f32(gguf, devices, p + "indexer.k_norm.weight", Shape{idx_head_dim}, io_buf);
            for (std::size_t r = 0; r < ws; ++r) {
                auto& lw = bw.ranks[r].layers[lu];
                lw.comp_norm = std::move(comp_norm[r]);
                lw.comp_wkv = std::move(comp_wkv[r]);
                if (!comp_wgate.empty()) {
                    lw.comp_wgate = std::move(comp_wgate[r]);
                }
                lw.idx_wk = std::move(idx_wk[r]);
                lw.idx_k_norm = std::move(idx_k_norm[r]);
            }
        }

        if (idx_sources.contains(l)) {
            auto idx_wq_b = load_replicated_bf16(
                gguf,
                devices,
                p + "indexer.attn_q_b.weight",
                checked_mul(idx_heads, idx_head_dim, "idx_wq_b"),
                q_lora,
                io_buf);
            auto idx_proj = load_replicated_bf16(gguf, devices, p + "indexer.proj.weight", idx_heads, geom.dim, io_buf);
            for (std::size_t r = 0; r < ws; ++r) {
                auto& lw = bw.ranks[r].layers[lu];
                lw.idx_wq_b = std::move(idx_wq_b[r]);
                lw.idx_weights_proj = std::move(idx_proj[r]);
            }
        }

        auto hc_attn_fn =
            load_replicated_f32(gguf, devices, p + "hc_attn_fn.weight", Shape{hc_mix_dim, hc_flat_k}, io_buf);
        auto hc_attn_base = load_replicated_f32(gguf, devices, p + "hc_attn_base.weight", Shape{hc_mix_dim}, io_buf);
        auto hc_attn_scale = load_replicated_f32(gguf, devices, p + "hc_attn_scale.weight", Shape{3}, io_buf);
        auto hc_ffn_fn =
            load_replicated_f32(gguf, devices, p + "hc_ffn_fn.weight", Shape{hc_mix_dim, hc_flat_k}, io_buf);
        auto hc_ffn_base = load_replicated_f32(gguf, devices, p + "hc_ffn_base.weight", Shape{hc_mix_dim}, io_buf);
        auto hc_ffn_scale = load_replicated_f32(gguf, devices, p + "hc_ffn_scale.weight", Shape{3}, io_buf);
        for (std::size_t r = 0; r < ws; ++r) {
            auto& lw = bw.ranks[r].layers[lu];
            lw.hc_attn_fn = std::move(hc_attn_fn[r]);
            lw.hc_attn_base = std::move(hc_attn_base[r]);
            lw.hc_attn_scale = std::move(hc_attn_scale[r]);
            lw.hc_ffn_fn = std::move(hc_ffn_fn[r]);
            lw.hc_ffn_base = std::move(hc_ffn_base[r]);
            lw.hc_ffn_scale = std::move(hc_ffn_scale[r]);
        }

        if (engram_layers.contains(l)) {
            auto wkv_st = gguf.find(p + "engram_wkv.weight");
            if (!wkv_st.has_value()) {
                wkv_st = gguf.find(p + "engram_kv.weight");
            }
            if (!wkv_st.has_value() || wkv_st->info == nullptr) {
                std::string msg = "missing required Engram projection (";
                msg += p;
                msg += "engram_wkv.weight or ";
                msg += p;
                msg += "engram_kv.weight)";
                throw LoadError(gguf.shard_paths()[0], msg);
            }
            const std::size_t engram_rows = checked_mul(hc_mult + 1u, geom.dim, "engram wkv rows");
            if (wkv_st->info->ne.size() != 2u || wkv_st->info->ne[0] == 0u) {
                throw LoadError(gguf.shard_paths()[wkv_st->shard], wkv_st->info->name + ": invalid 2-D shape");
            }
            const auto engram_in = static_cast<std::size_t>(wkv_st->info->ne[0]);
            auto engram_wkv = load_replicated_dense_matrix(
                gguf, devices, *wkv_st, engram_rows, engram_in, true, cfg, bw.fp8_repack_stats, io_buf);

            std::vector<Tensor> engram_q;
            std::vector<Tensor> engram_k;
            const auto q_st = gguf.find(p + "engram_q.weight");
            const auto k_st = gguf.find(p + "engram_k.weight");
            if (q_st.has_value() && k_st.has_value()) {
                engram_q = load_replicated_bf16_or_f32(gguf, devices, p + "engram_q.weight", hc_mult, geom.dim, io_buf);
                engram_k = load_replicated_bf16_or_f32(gguf, devices, p + "engram_k.weight", hc_mult, geom.dim, io_buf);
            } else if (gguf.find(p + "engram_gate.weight").has_value()) {
                engram_q =
                    load_replicated_f32(gguf, devices, p + "engram_gate.weight", Shape{hc_mult, geom.dim}, io_buf);
                const std::vector<float> ones(checked_mul(hc_mult, geom.dim, "engram ones"), 1.0f);
                const auto ones_bytes = std::as_bytes(std::span<const float>{ones});
                engram_k.reserve(ws);
                for (Device* dev : devices) {
                    engram_k.push_back(upload_bytes(*dev, ones_bytes, Shape{hc_mult, geom.dim}, DataType::F32));
                }
            } else {
                std::string msg = "missing Engram gate weights (";
                msg += p;
                msg += "engram_q/k.weight or ";
                msg += p;
                msg += "engram_gate.weight)";
                throw LoadError(gguf.shard_paths()[0], msg);
            }

            for (std::size_t r = 0; r < ws; ++r) {
                auto& lw = bw.ranks[r].layers[lu];
                lw.has_engram = true;
                lw.engram_wkv = std::move(engram_wkv[r]);
                lw.engram_q_weight = std::move(engram_q[r]);
                lw.engram_k_weight = std::move(engram_k[r]);
            }
        }

        auto gate_w =
            load_replicated_bf16_or_f32(gguf, devices, p + "ffn_gate_inp.weight", n_experts, geom.dim, io_buf);
        auto gate_b = load_replicated_f32(gguf, devices, p + "exp_probs_b.bias", Shape{n_experts}, io_buf);
        auto sh_w1 = load_col_parallel_matrix(
            gguf, devices, p + "ffn_gate_shexp.weight", moe_inter, geom.dim, true, cfg, bw.fp8_repack_stats, io_buf);
        auto sh_w3 = load_col_parallel_matrix(
            gguf, devices, p + "ffn_up_shexp.weight", moe_inter, geom.dim, true, cfg, bw.fp8_repack_stats, io_buf);
        auto sh_w2 = load_row_parallel_matrix(
            gguf, devices, p + "ffn_down_shexp.weight", geom.dim, moe_inter, true, cfg, bw.fp8_repack_stats, io_buf);

        for (std::size_t r = 0; r < ws; ++r) {
            auto& lw = bw.ranks[r].layers[lu];
            lw.ffn_gate_weight = std::move(gate_w[r]);
            lw.ffn_gate_bias = std::move(gate_b[r]);
            lw.shared_w1 = std::move(sh_w1[r]);
            lw.shared_w3 = std::move(sh_w3[r]);
            lw.shared_w2 = std::move(sh_w2[r]);
        }
    }

    // 4. Plan whole-expert EP4 local ownership budgets and upload Hot Expert pools.
    std::vector<std::size_t> rank_budgets(ws, cfg.vram_expert_budget_bytes);
    if (cfg.vram_expert_budget_bytes == 0u) {
        for (std::size_t r = 0; r < ws; ++r) {
            const std::size_t free = devices[r]->free_bytes();
            const std::size_t reserve = std::min(free / 4u, kAutoReserveMaxBytes);
            rank_budgets[r] = (free > reserve) ? (free - reserve) : 0u;
        }
    }

    bw.expert_slots =
        detail::plan_expert_slots(args.n_layers, args.n_routed_experts, cfg.world_size, layer_formats, rank_budgets);

    std::vector<std::byte> stage;
    for (int l = 0; l < args.n_layers; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& fmt = bw.expert_slots.layer_formats[lu];
        for (std::size_t r = 0; r < ws; ++r) {
            auto& pool = bw.expert_slots.pools[r][lu];
            const std::size_t e_local = pool.expert_ids.size();
            pool.w1 = create_device_tensor(Shape{e_local, moe_inter, geom.dim}, fmt.matrix_dtypes[0], *devices[r]);
            pool.w3 = create_device_tensor(Shape{e_local, moe_inter, geom.dim}, fmt.matrix_dtypes[1], *devices[r]);
            pool.w2 = create_device_tensor(Shape{e_local, geom.dim, moe_inter}, fmt.matrix_dtypes[2], *devices[r]);
            if (e_local == 0u) {
                continue;
            }
            const std::array<Tensor*, 3> targets{&pool.w1, &pool.w3, &pool.w2};
            for (std::size_t m = 0; m < 3u; ++m) {
                const std::size_t slice_bytes = fmt.matrix_slice_bytes[m];
                const bool check_ue8m0 = (gguf.expert_type(l, mats[m]) == gguf::Type::MXFP4);
                stage.resize(checked_mul(e_local, slice_bytes, "expert staging"));
                for (std::size_t slot = 0; slot < e_local; ++slot) {
                    const int e = pool.expert_ids[slot];
                    const FileRange range = gguf.expert_slice(l, mats[m], e);
                    const std::span<const std::byte> raw = gguf.read(range, io_buf);
                    if (check_ue8m0) {
                        const auto scan = scan_mxfp4_blocks_ue8m0(raw, kMaxSafeUe8m0);
                        if (!scan.ok()) {
                            throw LoadError(
                                gguf.shard_paths()[range.file],
                                "blk." + std::to_string(l) + ".ffn_" + mnames[m] + "_exps.weight expert " +
                                    std::to_string(e) + ": UE8M0 scale " + std::to_string(scan.first_bad_scale) +
                                    " exceeds max safe " + std::to_string(kMaxSafeUe8m0));
                        }
                    }
                    std::memcpy(stage.data() + slot * slice_bytes, raw.data(), slice_bytes);
                }
                copy_to_device(devices[r]->transfer_stream(), stage, *targets[m], 0);
                devices[r]->transfer_stream().synchronize();
            }
        }
    }

    for (Device* dev : devices) {
        dev->transfer_stream().synchronize();
        dev->compute_stream().synchronize();
    }
    return bw;
}

}  // namespace amiom::model
