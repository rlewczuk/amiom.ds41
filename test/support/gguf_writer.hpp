// SPDX-License-Identifier: Apache-2.0

// Pure-C++ in-process GGUF v3 writer for synthetic unit tests (keeps disk writes tiny).

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "amiom/loader/gguf.hpp"

namespace amiom::test {

class GgufWriter {
public:
    using SparsePatch = std::pair<std::uint64_t, std::vector<std::byte>>;

    void set_alignment(std::uint32_t alignment) {
        alignment_ = alignment;
        emit_alignment_ = true;
    }

    void add_string(std::string key, const std::string& value) {
        std::vector<std::byte> raw;
        append_string(raw, value);
        kvs_.push_back({std::move(key), gguf::ValueType::STRING, std::move(raw)});
    }

    void add_u8(std::string key, std::uint8_t value) { add_scalar(std::move(key), gguf::ValueType::UINT8, value); }
    void add_i8(std::string key, std::int8_t value) { add_scalar(std::move(key), gguf::ValueType::INT8, value); }
    void add_u16(std::string key, std::uint16_t value) { add_scalar(std::move(key), gguf::ValueType::UINT16, value); }
    void add_i16(std::string key, std::int16_t value) { add_scalar(std::move(key), gguf::ValueType::INT16, value); }
    void add_u32(std::string key, std::uint32_t value) { add_scalar(std::move(key), gguf::ValueType::UINT32, value); }
    void add_i32(std::string key, std::int32_t value) { add_scalar(std::move(key), gguf::ValueType::INT32, value); }
    void add_u64(std::string key, std::uint64_t value) { add_scalar(std::move(key), gguf::ValueType::UINT64, value); }
    void add_i64(std::string key, std::int64_t value) { add_scalar(std::move(key), gguf::ValueType::INT64, value); }
    void add_f32(std::string key, float value) { add_scalar(std::move(key), gguf::ValueType::FLOAT32, value); }
    void add_f64(std::string key, double value) { add_scalar(std::move(key), gguf::ValueType::FLOAT64, value); }

    void add_bool(std::string key, bool value) {
        add_scalar(std::move(key), gguf::ValueType::BOOL, static_cast<std::uint8_t>(value ? 1U : 0U));
    }

    void add_array_u8(std::string key, std::span<const std::uint8_t> values) {
        add_array(std::move(key), gguf::ValueType::UINT8, values);
    }
    void add_array_i8(std::string key, std::span<const std::int8_t> values) {
        add_array(std::move(key), gguf::ValueType::INT8, values);
    }
    void add_array_u16(std::string key, std::span<const std::uint16_t> values) {
        add_array(std::move(key), gguf::ValueType::UINT16, values);
    }
    void add_array_i16(std::string key, std::span<const std::int16_t> values) {
        add_array(std::move(key), gguf::ValueType::INT16, values);
    }
    void add_array_u32(std::string key, std::span<const std::uint32_t> values) {
        add_array(std::move(key), gguf::ValueType::UINT32, values);
    }
    void add_array_i32(std::string key, std::span<const std::int32_t> values) {
        add_array(std::move(key), gguf::ValueType::INT32, values);
    }
    void add_array_u64(std::string key, std::span<const std::uint64_t> values) {
        add_array(std::move(key), gguf::ValueType::UINT64, values);
    }
    void add_array_i64(std::string key, std::span<const std::int64_t> values) {
        add_array(std::move(key), gguf::ValueType::INT64, values);
    }
    void add_array_f32(std::string key, std::span<const float> values) {
        add_array(std::move(key), gguf::ValueType::FLOAT32, values);
    }
    void add_array_f64(std::string key, std::span<const double> values) {
        add_array(std::move(key), gguf::ValueType::FLOAT64, values);
    }
    void add_array_bool(std::string key, const std::vector<bool>& values) {
        std::vector<std::byte> raw;
        append_val<std::uint32_t>(raw, static_cast<std::uint32_t>(gguf::ValueType::BOOL));
        append_val<std::uint64_t>(raw, values.size());
        for (const bool v : values) {
            append_val<std::uint8_t>(raw, static_cast<std::uint8_t>(v ? 1U : 0U));
        }
        kvs_.push_back({std::move(key), gguf::ValueType::ARRAY, std::move(raw)});
    }
    void add_array_string(std::string key, std::span<const std::string> values) {
        std::vector<std::byte> raw;
        append_val<std::uint32_t>(raw, static_cast<std::uint32_t>(gguf::ValueType::STRING));
        append_val<std::uint64_t>(raw, values.size());
        for (const auto& s : values) {
            append_string(raw, s);
        }
        kvs_.push_back({std::move(key), gguf::ValueType::ARRAY, std::move(raw)});
    }

    // Convenience alias matching ttiom::test::GgufWriter.
    void add_i32_array(std::string key, std::span<const std::int32_t> values) { add_array_i32(std::move(key), values); }

    void add_tensor(
        std::string name, gguf::Type type, std::vector<std::uint64_t> ne, std::vector<std::byte> payload = {}) {
        const auto tr = gguf::traits(type);
        std::uint64_t elems = 1;
        for (std::uint64_t n : ne) {
            elems *= n;
        }
        const std::uint64_t expected_bytes = (elems / tr.block_elems) * tr.block_bytes;
        if (payload.empty()) {
            payload.resize(expected_bytes);
            for (std::size_t i = 0; i < payload.size(); ++i) {
                payload[i] = static_cast<std::byte>((i * 131U + 17U) & 0xFFU);
            }
        } else if (payload.size() != expected_bytes) {
            throw std::invalid_argument("GgufWriter: payload size mismatch for " + name);
        }
        tensors_.push_back({std::move(name), type, std::move(ne), std::move(payload), false, 0u, {}});
    }

    // Adds a tensor whose logical payload is all zero bytes with only `patches` written
    // (offset relative to the tensor payload). write() emits it as a sparse file.
    void add_sparse_tensor(
        std::string name, gguf::Type type, std::vector<std::uint64_t> ne, std::vector<SparsePatch> patches = {}) {
        const auto tr = gguf::traits(type);
        std::uint64_t elems = 1;
        for (std::uint64_t n : ne) {
            elems *= n;
        }
        const std::uint64_t expected_bytes = (elems / tr.block_elems) * tr.block_bytes;
        for (const auto& [offset, bytes] : patches) {
            if (offset > expected_bytes || bytes.size() > expected_bytes - offset) {
                throw std::invalid_argument("GgufWriter: sparse patch out of bounds for " + name);
            }
        }
        tensors_.push_back({std::move(name), type, std::move(ne), {}, true, expected_bytes, std::move(patches)});
    }

    [[nodiscard]] std::vector<std::byte> serialize(bool pad_end = false) const {
        std::vector<std::byte> out;
        out.reserve(4096);
        std::vector<std::uint64_t> rel_offsets;
        append_prefix(out, rel_offsets);

        if (!tensors_.empty()) {
            pad_to(out, round_up(out.size(), alignment_));
            for (std::size_t i = 0; i < tensors_.size(); ++i) {
                const auto& t = tensors_[i];
                if (t.sparse) {
                    const std::size_t base = out.size();
                    out.resize(base + static_cast<std::size_t>(t.logical_size), std::byte{0});
                    for (const auto& [offset, bytes] : t.patches) {
                        std::memcpy(out.data() + base + offset, bytes.data(), bytes.size());
                    }
                } else {
                    out.insert(out.end(), t.payload.begin(), t.payload.end());
                }
                if (pad_end || i + 1 < tensors_.size()) {
                    pad_to(out, round_up(out.size(), alignment_));
                }
            }
        }
        return out;
    }

    void write(const std::filesystem::path& path, bool pad_end = false) const {
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path());
        }
        const bool any_sparse = std::any_of(tensors_.begin(), tensors_.end(), [](const Tensor& t) { return t.sparse; });
        if (!any_sparse) {
            const std::vector<std::byte> out = serialize(pad_end);
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
            if (!f) {
                throw std::runtime_error("GgufWriter: failed to write " + path.string());
            }
            return;
        }

        std::vector<std::byte> header;
        header.reserve(4096);
        std::vector<std::uint64_t> rel_offsets;
        append_prefix(header, rel_offsets);
        pad_to(header, round_up(header.size(), alignment_));
        const std::uint64_t data_offset = header.size();

        std::uint64_t total_size = data_offset;
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            const std::uint64_t size = payload_size(tensors_[i]);
            total_size += size;
            if (pad_end || i + 1 < tensors_.size()) {
                total_size += round_up(size, alignment_) - size;
            }
        }

        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            const auto& t = tensors_[i];
            const std::uint64_t base = data_offset + rel_offsets[i];
            if (t.sparse) {
                for (const auto& [offset, bytes] : t.patches) {
                    f.seekp(static_cast<std::streamoff>(base + offset));
                    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
                }
            } else {
                f.seekp(static_cast<std::streamoff>(base));
                f.write(
                    reinterpret_cast<const char*>(t.payload.data()), static_cast<std::streamsize>(t.payload.size()));
            }
        }
        f.close();
        if (!f) {
            throw std::runtime_error("GgufWriter: failed to write " + path.string());
        }
        std::filesystem::resize_file(path, total_size);
    }

private:
    struct Kv {
        std::string key;
        gguf::ValueType type;
        std::vector<std::byte> raw;
    };
    struct Tensor {
        std::string name;
        gguf::Type type;
        std::vector<std::uint64_t> ne;
        std::vector<std::byte> payload;
        bool sparse = false;
        std::uint64_t logical_size = 0;
        std::vector<SparsePatch> patches;
    };

    [[nodiscard]] static std::uint64_t payload_size(const Tensor& t) noexcept {
        return t.sparse ? t.logical_size : static_cast<std::uint64_t>(t.payload.size());
    }

    void append_prefix(std::vector<std::byte>& out, std::vector<std::uint64_t>& rel_offsets) const {
        append_bytes(out, "GGUF", 4);
        append_val<std::uint32_t>(out, 3);
        append_val<std::uint64_t>(out, tensors_.size());
        const std::uint64_t n_kv = kvs_.size() + (emit_alignment_ ? 1U : 0U);
        append_val<std::uint64_t>(out, n_kv);

        if (emit_alignment_) {
            append_string(out, "general.alignment");
            append_val<std::uint32_t>(out, static_cast<std::uint32_t>(gguf::ValueType::UINT32));
            append_val<std::uint32_t>(out, alignment_);
        }
        for (const auto& kv : kvs_) {
            append_string(out, kv.key);
            append_val<std::uint32_t>(out, static_cast<std::uint32_t>(kv.type));
            out.insert(out.end(), kv.raw.begin(), kv.raw.end());
        }

        rel_offsets.resize(tensors_.size());
        std::uint64_t rel_offset = 0;
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            const auto& t = tensors_[i];
            append_string(out, t.name);
            append_val<std::uint32_t>(out, static_cast<std::uint32_t>(t.ne.size()));
            for (std::uint64_t n : t.ne) {
                append_val<std::uint64_t>(out, n);
            }
            append_val<std::uint32_t>(out, static_cast<std::uint32_t>(t.type));
            append_val<std::uint64_t>(out, rel_offset);
            rel_offsets[i] = rel_offset;
            rel_offset += round_up(payload_size(t), alignment_);
        }
    }

    template <class T>
    void add_scalar(std::string key, gguf::ValueType type, T value) {
        std::vector<std::byte> raw;
        append_val<T>(raw, value);
        kvs_.push_back({std::move(key), type, std::move(raw)});
    }

    template <class T>
    void add_array(std::string key, gguf::ValueType elem_type, std::span<const T> values) {
        std::vector<std::byte> raw;
        append_val<std::uint32_t>(raw, static_cast<std::uint32_t>(elem_type));
        append_val<std::uint64_t>(raw, values.size());
        for (const T& v : values) {
            append_val<T>(raw, v);
        }
        kvs_.push_back({std::move(key), gguf::ValueType::ARRAY, std::move(raw)});
    }

    template <class T>
    static void append_val(std::vector<std::byte>& out, T value) {
        const std::size_t old = out.size();
        out.resize(old + sizeof(T));
        std::memcpy(out.data() + old, &value, sizeof(T));
    }

    static void append_bytes(std::vector<std::byte>& out, const void* src, std::size_t n) {
        const std::size_t old = out.size();
        out.resize(old + n);
        std::memcpy(out.data() + old, src, n);
    }

    static void append_string(std::vector<std::byte>& out, const std::string& s) {
        append_val<std::uint64_t>(out, s.size());
        append_bytes(out, s.data(), s.size());
    }

    static std::uint64_t round_up(std::uint64_t x, std::uint32_t a) { return (x + a - 1) / a * a; }

    static void pad_to(std::vector<std::byte>& out, std::size_t target) {
        if (target > out.size()) {
            out.resize(target, std::byte{0});
        }
    }

    std::uint32_t alignment_ = 32;
    bool emit_alignment_ = false;
    std::vector<Kv> kvs_;
    std::vector<Tensor> tensors_;
};

}  // namespace amiom::test
