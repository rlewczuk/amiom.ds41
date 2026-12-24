// SPDX-License-Identifier: Apache-2.0
//
// The header parse and range checks are adapted from tt-metal's
// tt-train/sources/ttml/serialization/safetensors.cpp (visit_safetensors_file,
// le64, and the BF16 branch of bytes_to_float_vec), Apache-2.0, commit
// 962a1f71e69d4c9a67947f5932b4158a9bc6c134 (Copyright 2026 Tenstorrent USA, Inc.).

#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "amiom/model/kv_cache.hpp"
#include "amiom/model/step_state.hpp"
#include "amiom/tensor.hpp"

namespace amiom::test {

inline constexpr float kDefaultTieTol = 1e-2f;

[[nodiscard]] inline float bf16_to_float(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(std::uint32_t{bits} << 16);
}

[[nodiscard]] inline std::uint16_t float_to_bf16_rne(float v) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        if ((bits & 0x007FFFFFu) != 0u) {
            return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);  // quiet NaN
        }
        return static_cast<std::uint16_t>(bits >> 16);  // +/-Inf
    }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    const std::uint32_t rounded = bits + 0x00007FFFu + lsb;
    return static_cast<std::uint16_t>(rounded >> 16);
}

[[nodiscard]] inline std::vector<float> bf16_to_float_vec(std::span<const std::uint16_t> bf16) {
    std::vector<float> out(bf16.size());
    for (std::size_t i = 0; i < bf16.size(); ++i) {
        out[i] = bf16_to_float(bf16[i]);
    }
    return out;
}

// One safetensors file of RefDump golden data, mapped read-only for the object's lifetime.
// Spans returned by data<T>() point directly into the mapping. Every error names the file
// (and tensor name when applicable).
class RefDump {
public:
    [[nodiscard]] static RefDump open(const std::filesystem::path& path) {
        RefDump dump;
        dump.path_ = path;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            dump.fail(std::string("cannot open: ") + std::strerror(errno));
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            const int err = errno;
            ::close(fd);
            dump.fail(std::string("fstat failed: ") + std::strerror(err));
        }
        const auto size = static_cast<std::size_t>(st.st_size);
        if (size < 8u) {
            ::close(fd);
            dump.fail("too small for a safetensors header");
        }
        void* map = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        const int err = errno;
        ::close(fd);  // the mapping stays valid after close
        if (map == MAP_FAILED) {
            dump.fail(std::string("mmap failed: ") + std::strerror(err));
        }
        dump.map_ = static_cast<const std::byte*>(map);
        dump.map_size_ = size;
        ::madvise(map, size, MADV_RANDOM);
        dump.parse();
        ::madvise(map, size, MADV_NORMAL);
        return dump;
    }

    [[nodiscard]] static std::vector<RefDump> open_all(
        const std::vector<std::filesystem::path>& paths, unsigned threads = 4) {
        std::vector<std::optional<RefDump>> opened(paths.size());
        std::vector<std::exception_ptr> errors(paths.size());
        std::atomic<std::size_t> next{0};
        {
            std::vector<std::jthread> pool;
            const auto n = std::min<std::size_t>(std::max(threads, 1u), paths.size());
            pool.reserve(n);
            for (std::size_t t = 0; t < n; ++t) {
                pool.emplace_back([&] {
                    for (std::size_t i = 0; (i = next.fetch_add(1)) < paths.size();) {
                        try {
                            opened[i].emplace(open(paths[i]));
                        } catch (...) {
                            errors[i] = std::current_exception();
                        }
                    }
                });
            }
        }
        std::vector<RefDump> out;
        out.reserve(paths.size());
        for (std::size_t i = 0; i < paths.size(); ++i) {
            if (errors[i]) {
                std::rethrow_exception(errors[i]);
            }
            auto& slot = opened[i];
            if (!slot) {
                throw std::logic_error("RefDump::open_all: " + paths[i].string() + " was neither opened nor failed");
            }
            out.push_back(std::move(*slot));
        }
        return out;
    }

    RefDump(const RefDump&) = delete;
    RefDump& operator=(const RefDump&) = delete;
    RefDump(RefDump&& other) noexcept { swap(other); }
    RefDump& operator=(RefDump&& other) noexcept {
        if (this != &other) {
            RefDump gone(std::move(other));
            swap(gone);
        }
        return *this;
    }
    ~RefDump() {
        if (map_ != nullptr) {
            ::munmap(const_cast<std::byte*>(map_), map_size_);
        }
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

    [[nodiscard]] bool has(const std::string& name) const noexcept { return tensors_.find(name) != tensors_.end(); }

    [[nodiscard]] std::vector<std::string> names() const {
        std::vector<std::string> out;
        out.reserve(tensors_.size());
        for (const auto& [name, t] : tensors_) {
            (void)t;
            out.push_back(name);
        }
        return out;
    }

    // BF16, F32, I64, I32, I8, U8, BOOL, F8_E4M3 or F8_E8M0.
    [[nodiscard]] const std::string& dtype(const std::string& name) const { return tensor(name).dtype; }
    [[nodiscard]] const std::vector<std::int64_t>& shape(const std::string& name) const { return tensor(name).shape; }

    [[nodiscard]] bool has_metadata(const std::string& key) const noexcept {
        return metadata_.find(key) != metadata_.end();
    }

    [[nodiscard]] const std::string& metadata(const std::string& key) const {
        const auto it = metadata_.find(key);
        if (it == metadata_.end()) {
            throw std::out_of_range(path_.string() + ": no metadata key " + key);
        }
        return it->second;
    }

    [[nodiscard]] std::span<const std::byte> raw_bytes(const std::string& name) const {
        const Tensor& t = tensor(name);
        if (t.size == 0u) {
            return {};
        }
        return {map_ + data_offset_ + t.begin, t.size};
    }

    // T: std::uint16_t for BF16 (raw bits), float for F32, std::int64_t for I64,
    // std::int32_t for I32, std::int8_t for I8, std::uint8_t for U8, BOOL, F8_E4M3 and F8_E8M0.
    template <class T>
    [[nodiscard]] std::span<const T> data(const std::string& name) const {
        const Tensor& t = tensor(name);
        if (!type_matches<T>(t.dtype)) {
            fail("tensor " + name + " has dtype " + t.dtype + ", not " + type_name<T>());
        }
        if (t.size == 0u) {
            return {};
        }
        const std::byte* p = map_ + data_offset_ + t.begin;
        if (reinterpret_cast<std::uintptr_t>(p) % alignof(T) != 0u) {
            fail("tensor " + name + " is not aligned for " + type_name<T>());
        }
        return {reinterpret_cast<const T*>(p), t.size / sizeof(T)};
    }

private:
    struct Tensor {
        std::string dtype;
        std::vector<std::int64_t> shape;
        std::size_t begin = 0;  // byte offset inside the data section
        std::size_t size = 0;   // byte size
    };

    RefDump() = default;

    void swap(RefDump& other) noexcept {
        std::swap(path_, other.path_);
        std::swap(map_, other.map_);
        std::swap(map_size_, other.map_size_);
        std::swap(data_offset_, other.data_offset_);
        std::swap(tensors_, other.tensors_);
        std::swap(metadata_, other.metadata_);
    }

    [[noreturn]] void fail(const std::string& what) const { throw std::runtime_error(path_.string() + ": " + what); }

    const Tensor& tensor(const std::string& name) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::out_of_range(path_.string() + ": no tensor " + name);
        }
        return it->second;
    }

    static std::size_t element_size(const std::string& dt) noexcept {
        if (dt == "F32" || dt == "I32") {
            return 4u;
        }
        if (dt == "I64") {
            return 8u;
        }
        if (dt == "BF16") {
            return 2u;
        }
        if (dt == "U8" || dt == "I8" || dt == "BOOL" || dt == "F8_E4M3" || dt == "F8_E8M0") {
            return 1u;
        }
        return 0u;
    }

    template <class T>
    static bool type_matches(const std::string& dt) noexcept {
        if constexpr (std::is_same_v<T, std::uint16_t>) {
            return dt == "BF16";
        } else if constexpr (std::is_same_v<T, float>) {
            return dt == "F32";
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
            return dt == "I64";
        } else if constexpr (std::is_same_v<T, std::int32_t>) {
            return dt == "I32";
        } else if constexpr (std::is_same_v<T, std::int8_t>) {
            return dt == "I8";
        } else if constexpr (std::is_same_v<T, std::uint8_t>) {
            return dt == "U8" || dt == "BOOL" || dt == "F8_E4M3" || dt == "F8_E8M0";
        } else {
            static_assert(!sizeof(T), "RefDump::data<T>: T is not a supported dump element type");
            return false;
        }
    }

    template <class T>
    static const char* type_name() noexcept {
        if constexpr (std::is_same_v<T, std::uint16_t>) {
            return "std::uint16_t";
        } else if constexpr (std::is_same_v<T, float>) {
            return "float";
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
            return "std::int64_t";
        } else if constexpr (std::is_same_v<T, std::int32_t>) {
            return "std::int32_t";
        } else if constexpr (std::is_same_v<T, std::int8_t>) {
            return "std::int8_t";
        } else {
            return "std::uint8_t";
        }
    }

    static std::uint64_t le64(const std::byte* p) noexcept {
        std::uint64_t v = 0;
        for (int i = 7; i >= 0; --i) {
            v = (v << 8u) | std::to_integer<std::uint64_t>(p[i]);
        }
        return v;
    }

    void parse() {
        const std::uint64_t header_len = le64(map_);
        if (header_len > map_size_ - 8u) {
            fail("header length " + std::to_string(header_len) + " is past the end of the file");
        }
        data_offset_ = 8u + static_cast<std::size_t>(header_len);
        const std::size_t data_size = map_size_ - data_offset_;
        const auto* header = reinterpret_cast<const char*>(map_ + 8u);
        try {
            const auto json = nlohmann::json::parse(header, header + header_len);
            if (!json.is_object()) {
                fail("bad safetensors header: root is not a JSON object");
            }
            for (const auto& [name, obj] : json.items()) {
                if (name == "__metadata__") {
                    for (const auto& [key, value] : obj.items()) {
                        metadata_[key] = value.get<std::string>();
                    }
                    continue;
                }
                add_tensor(name, obj, data_size);
            }
        } catch (const nlohmann::json::exception& e) {
            fail(std::string("bad safetensors header: ") + e.what());
        }
    }

    void add_tensor(const std::string& name, const nlohmann::json& obj, std::size_t data_size) {
        Tensor t;
        t.dtype = obj.at("dtype").get<std::string>();
        const std::size_t elem = element_size(t.dtype);
        if (elem == 0u) {
            fail("tensor " + name + " has an unsupported dtype " + t.dtype);
        }
        std::uint64_t count = 1u;
        for (const auto& d : obj.at("shape")) {
            if (!d.is_number_integer() || d.get<std::int64_t>() < 0) {
                fail("tensor " + name + " has a bad dimension " + d.dump());
            }
            const auto dim = d.get<std::uint64_t>();
            if (dim != 0u && count > std::numeric_limits<std::uint64_t>::max() / elem / dim) {
                fail("tensor " + name + " is too large");
            }
            count *= dim;
            t.shape.push_back(static_cast<std::int64_t>(dim));
        }
        const auto& offsets = obj.at("data_offsets");
        const auto begin = offsets.at(0).get<std::uint64_t>();
        const auto end = offsets.at(1).get<std::uint64_t>();
        if (begin > end || end > data_size) {
            fail(
                "tensor " + name + " has data_offsets [" + std::to_string(begin) + ", " + std::to_string(end) +
                "] outside the " + std::to_string(data_size) + " data bytes");
        }
        if (end - begin != count * elem) {
            fail(
                "tensor " + name + " has " + std::to_string(end - begin) + " bytes, not the " +
                std::to_string(count * elem) + " of its dtype and shape");
        }
        t.begin = static_cast<std::size_t>(begin);
        t.size = static_cast<std::size_t>(end - begin);
        tensors_.emplace(name, std::move(t));
    }

    std::filesystem::path path_;
    const std::byte* map_ = nullptr;
    std::size_t map_size_ = 0;
    std::size_t data_offset_ = 0;
    std::map<std::string, Tensor> tensors_;
    std::map<std::string, std::string> metadata_;
};

// Prompt and golden greedy decode token sequences from ids.json.
struct PromptIds {
    std::vector<std::int32_t> prompt;
    std::vector<std::int32_t> decode;
};

[[nodiscard]] inline PromptIds load_ids_json(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f.good()) {
        throw std::runtime_error(path.string() + ": cannot open ids.json");
    }
    nlohmann::json j;
    try {
        f >> j;
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(path.string() + ": bad ids.json: " + e.what());
    }
    PromptIds out;
    if (!j.is_object() || !j.contains("prompt") || !j.contains("decode")) {
        throw std::runtime_error(path.string() + ": ids.json missing prompt or decode arrays");
    }
    for (const auto& v : j.at("prompt")) {
        out.prompt.push_back(v.get<std::int32_t>());
    }
    for (const auto& v : j.at("decode")) {
        out.decode.push_back(v.get<std::int32_t>());
    }
    return out;
}

// -----------------------------------------------------------------------------
// Numerical metrics (float64 accumulation)
// -----------------------------------------------------------------------------

[[nodiscard]] inline double rel_l2(std::span<const float> actual, std::span<const float> golden) {
    if (actual.size() != golden.size()) {
        throw std::invalid_argument("rel_l2: span size mismatch");
    }
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double g = static_cast<double>(golden[i]);
        if (!std::isfinite(a) || !std::isfinite(g)) {
            if (std::isnan(a) && std::isnan(g)) {
                continue;
            }
            if (a == g) {
                continue;
            }
            return std::numeric_limits<double>::infinity();
        }
        const double d = a - g;
        diff_sq += d * d;
        ref_sq += g * g;
    }
    if (ref_sq == 0.0) {
        return (diff_sq == 0.0) ? 0.0 : std::numeric_limits<double>::infinity();
    }
    return std::sqrt(diff_sq) / std::sqrt(ref_sq);
}

[[nodiscard]] inline double max_abs(std::span<const float> actual, std::span<const float> golden) {
    if (actual.size() != golden.size()) {
        throw std::invalid_argument("max_abs: span size mismatch");
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double g = static_cast<double>(golden[i]);
        if (!std::isfinite(a) || !std::isfinite(g)) {
            if (std::isnan(a) && std::isnan(g)) {
                continue;
            }
            if (a == g) {
                continue;
            }
            return std::numeric_limits<double>::infinity();
        }
        const double d = std::abs(a - g);
        if (d > worst) {
            worst = d;
        }
    }
    return worst;
}

[[nodiscard]] inline double cosine_sim(std::span<const float> actual, std::span<const float> golden) {
    if (actual.size() != golden.size()) {
        throw std::invalid_argument("cosine_sim: span size mismatch");
    }
    double dot = 0.0;
    double na = 0.0;
    double ng = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double g = static_cast<double>(golden[i]);
        if (!std::isfinite(a) || !std::isfinite(g)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        dot += a * g;
        na += a * a;
        ng += g * g;
    }
    if (na == 0.0 && ng == 0.0) {
        return 1.0;
    }
    if (na == 0.0 || ng == 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(ng));
}

// KL(golden || actual) in float64 via numerically stable log-softmax.
[[nodiscard]] inline double kl_divergence(std::span<const float> golden_logits, std::span<const float> actual_logits) {
    if (golden_logits.size() != actual_logits.size() || golden_logits.empty()) {
        throw std::invalid_argument("kl_divergence: logit spans must be non-empty and equal length");
    }
    double max_g = -std::numeric_limits<double>::infinity();
    double max_a = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < golden_logits.size(); ++i) {
        const double g = static_cast<double>(golden_logits[i]);
        const double a = static_cast<double>(actual_logits[i]);
        if (!std::isfinite(g) || !std::isfinite(a)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (g > max_g) {
            max_g = g;
        }
        if (a > max_a) {
            max_a = a;
        }
    }
    double sum_exp_g = 0.0;
    double sum_exp_a = 0.0;
    for (std::size_t i = 0; i < golden_logits.size(); ++i) {
        sum_exp_g += std::exp(static_cast<double>(golden_logits[i]) - max_g);
        sum_exp_a += std::exp(static_cast<double>(actual_logits[i]) - max_a);
    }
    if (!(sum_exp_g > 0.0) || !(sum_exp_a > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double lse_g = max_g + std::log(sum_exp_g);
    const double lse_a = max_a + std::log(sum_exp_a);
    double kl = 0.0;
    for (std::size_t i = 0; i < golden_logits.size(); ++i) {
        const double lp = static_cast<double>(golden_logits[i]) - lse_g;
        const double lq = static_cast<double>(actual_logits[i]) - lse_a;
        const double p = std::exp(lp);
        kl += p * (lp - lq);
    }
    return (kl < 0.0 && kl > -1e-12) ? 0.0 : kl;
}

// Ties broken to the lowest token ID (per src/ttiom.ds41/docs/REFDATA.md).
// Returns -1 if any logit is NaN so leading NaNs never silently resolve to token ID 0.
[[nodiscard]] inline std::int32_t argmax_lowest_tie(std::span<const float> logits) {
    if (logits.empty()) {
        throw std::invalid_argument("argmax_lowest_tie: empty logits");
    }
    for (float v : logits) {
        if (std::isnan(v)) {
            return -1;
        }
    }
    std::int32_t best_id = 0;
    float best_val = logits[0];
    for (std::size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = static_cast<std::int32_t>(i);
        }
    }
    return best_id;
}

[[nodiscard]] inline bool top1_match(std::span<const float> actual_logits, std::span<const float> golden_logits) {
    if (actual_logits.size() != golden_logits.size() || actual_logits.empty()) {
        throw std::invalid_argument("top1_match: logit spans must be non-empty and equal length");
    }
    for (std::size_t i = 0; i < actual_logits.size(); ++i) {
        if (!std::isfinite(actual_logits[i]) || !std::isfinite(golden_logits[i])) {
            return false;
        }
    }
    return argmax_lowest_tie(actual_logits) == argmax_lowest_tie(golden_logits);
}

struct TopkCheckResult {
    bool equal = false;
    bool exact = false;
    double max_gap = 0.0;
    double score_scale = 0.0;
};

// Compares one row of actual_ids vs golden_ids (dropping negative sentinel IDs) as sets,
// allowing symmetric-difference entries whose score in golden_scores is within
// tie_tol * max_finite(|golden_scores|) of the k-th largest score.
[[nodiscard]] inline TopkCheckResult topk_check_mod_ties(
    std::span<const std::int32_t> actual_ids,
    std::span<const std::int32_t> golden_ids,
    std::span<const float> golden_scores,
    float tie_tol = kDefaultTieTol) {
    std::vector<std::int32_t> a;
    std::vector<std::int32_t> g;
    a.reserve(actual_ids.size());
    g.reserve(golden_ids.size());
    for (std::int32_t id : actual_ids) {
        if (id >= 0) {
            a.push_back(id);
        }
    }
    for (std::int32_t id : golden_ids) {
        if (id >= 0) {
            g.push_back(id);
        }
    }
    std::sort(a.begin(), a.end());
    a.erase(std::unique(a.begin(), a.end()), a.end());
    std::sort(g.begin(), g.end());
    g.erase(std::unique(g.begin(), g.end()), g.end());

    TopkCheckResult res{};
    if (a == g) {
        res.equal = true;
        res.exact = true;
        return res;
    }
    if (a.size() != g.size()) {
        res.equal = false;
        res.max_gap = std::numeric_limits<double>::infinity();
        return res;
    }
    const std::size_t k = g.size();
    if (k == 0u) {
        res.equal = true;
        res.exact = true;
        return res;
    }
    if (golden_scores.size() < k) {
        res.equal = false;
        res.max_gap = std::numeric_limits<double>::infinity();
        return res;
    }

    // k-th largest score (descending) and max finite |score|.
    std::vector<float> sorted_scores(golden_scores.begin(), golden_scores.end());
    std::nth_element(
        sorted_scores.begin(),
        sorted_scores.begin() + static_cast<std::ptrdiff_t>(k - 1u),
        sorted_scores.end(),
        [](float x, float y) {
            // NaN sorts last so valid scores come first.
            if (std::isnan(x)) {
                return false;
            }
            if (std::isnan(y)) {
                return true;
            }
            return x > y;
        });
    const float kth = sorted_scores[k - 1u];

    double scale = 0.0;
    for (float s : golden_scores) {
        if (std::isfinite(s)) {
            scale = std::max(scale, std::abs(static_cast<double>(s)));
        }
    }
    res.score_scale = scale;

    std::vector<std::int32_t> sym_diff;
    std::set_symmetric_difference(a.begin(), a.end(), g.begin(), g.end(), std::back_inserter(sym_diff));

    bool all_tied = true;
    double max_gap = 0.0;
    const double tol_abs = static_cast<double>(tie_tol) * scale;
    for (std::int32_t idx : sym_diff) {
        if (idx < 0 || static_cast<std::size_t>(idx) >= golden_scores.size()) {
            all_tied = false;
            max_gap = std::numeric_limits<double>::infinity();
            continue;
        }
        const float s = golden_scores[static_cast<std::size_t>(idx)];
        const double dist = std::abs(static_cast<double>(s) - static_cast<double>(kth));
        if (std::isfinite(dist)) {
            max_gap = std::max(max_gap, dist);
        } else {
            max_gap = std::numeric_limits<double>::infinity();
        }
        const bool tied = (s == kth) || (std::isfinite(dist) && dist <= tol_abs);
        if (!tied) {
            all_tied = false;
        }
    }
    res.equal = all_tied;
    res.exact = false;
    res.max_gap = max_gap;
    return res;
}

[[nodiscard]] inline bool topk_equal_mod_ties(
    std::span<const std::int32_t> actual_ids,
    std::span<const std::int32_t> golden_ids,
    std::span<const float> golden_scores,
    float tie_tol = kDefaultTieTol) {
    return topk_check_mod_ties(actual_ids, golden_ids, golden_scores, tie_tol).equal;
}

// -----------------------------------------------------------------------------
// CompareMode & DebugTapHook driver (Chain / PerLayer / Forced)
// -----------------------------------------------------------------------------

enum class CompareMode : std::uint8_t {
    Chain,
    PerLayer,
    Forced,
};

[[nodiscard]] inline bool should_inject_point(
    CompareMode mode, int /*layer*/, std::string_view point, bool is_engram_layer) noexcept {
    switch (mode) {
        case CompareMode::Chain: return true;
        case CompareMode::PerLayer:
            if (point == "attn.topk" || point == "router.picks" || point == "attn.pre_mix") {
                return true;
            }
            if (is_engram_layer) {
                return point == "engram.in";
            }
            return point == "in";
        case CompareMode::Forced: return point == "attn.topk" || point == "router.picks";
    }
    return false;
}

struct PointComparison {
    int layer = -1;
    std::string point;
    bool is_set = false;
    double rel_l2_val = 0.0;
    double max_abs_val = 0.0;
    double cosine_val = 1.0;
    std::size_t set_rows = 0;
    std::size_t set_unequal = 0;
    std::size_t set_untied = 0;
    double set_max_gap = 0.0;
    double set_agree_frac = 1.0;
};

// Reusable DebugTapHook driver for Chain / PerLayer / Forced comparisons against RefDump.
// Handles GPU D2H observation (rank 0 compute_stream), float/BF16/I64/I32/U32 conversions,
// tiled indexer.score accumulation, index_source lookup, attn.topk window-column parity and
// offset translation, indexer.candidates block-mask checks, ratio-2 odd-row extraction, and
// golden injection back onto rank 0.
struct RefCompareDriver {
    struct StepContext {
        std::vector<const RefDump*> layer_dumps;  // indexed by layer [0..n_layers-1]
        const RefDump* top_dump = nullptr;
        std::size_t active_rows = 0;       // rows compared/injected (overlap rows when local_row_offset > 0)
        std::size_t local_row_offset = 0;  // start row inside device tensor (for chunked overlap)
        std::size_t total_local_rows = 0;  // total live rows in device tensor (0 -> local_row_offset + active_rows)
        std::size_t golden_row_offset = 0;
        std::int64_t step_start_pos = 0;  // global token position of device row 0
        std::size_t golden_window_cols = 0;
        std::int32_t golden_window_offset = 0;  // T for prefill, window_size for decode
        std::size_t amiom_window_cols = 128;
        std::size_t amiom_window_ring_slots = 0;  // >0 maps SWA ring slots <-> canonical token positions
        std::int64_t amiom_window_ring_base = 0;
        std::size_t amiom_index_topk = 512;
        std::size_t candidate_block_size = 8;
        bool observe_enabled = true;
        std::function<std::int32_t(int layer)> amiom_window_offset_for_layer{};
        std::function<int(int layer)> index_source_for_layer{};
        std::function<int(int layer)> compress_ratio_for_layer{};
        std::function<bool(int layer)> is_engram_layer{};
        std::function<bool(int layer, std::string_view point)> skip_point{};
        std::function<bool(int layer, std::string_view point)> skip_observe{};
        // Optional point-specific float transform before comparison (e.g. unpadding/unscaling 1017).
        std::function<std::vector<float>(int layer, std::string_view point, const std::vector<float>& actual)>
            transform_actual_float{};
        // Optional point-specific golden transform before injection (e.g. prefix-zero-padding 1017).
        std::function<std::vector<float>(int layer, std::string_view point, const std::vector<float>& golden)>
            transform_golden_inject{};
        // Optional external override for points not stored in the layer dump (e.g. checkpoint-gathered engram.rows).
        std::function<bool(int layer, std::string_view point, Tensor& t)> custom_inject{};
        // Optional callback fired immediately after each PointComparison is recorded.
        std::function<void(const PointComparison&)> on_comparison{};
    };

    CompareMode mode = CompareMode::Chain;
    float tie_tol = kDefaultTieTol;
    StepContext ctx{};
    std::vector<PointComparison> results;
    // Accumulated indexer.score per index source layer [total_local_rows, cols] for tie checking.
    std::map<int, std::pair<std::size_t, std::vector<float>>> cached_indexer_scores;
    std::map<int, std::size_t> indexer_score_row_cursor;

    void begin_step(StepContext next_ctx, bool clear_results = false) {
        ctx = std::move(next_ctx);
        cached_indexer_scores.clear();
        indexer_score_row_cursor.clear();
        if (clear_results) {
            results.clear();
        }
    }

    [[nodiscard]] std::size_t effective_total_local_rows() const {
        const std::size_t min_total = ctx.local_row_offset + ctx.active_rows;
        if (ctx.total_local_rows == 0u) {
            return min_total;
        }
        if (ctx.total_local_rows < min_total) {
            throw std::invalid_argument(
                "RefCompareDriver: total_local_rows (" + std::to_string(ctx.total_local_rows) +
                ") < local_row_offset + active_rows (" + std::to_string(min_total) + ")");
        }
        return ctx.total_local_rows;
    }

    [[nodiscard]] const RefDump* dump_for_layer(int layer) const noexcept {
        if (layer < 0) {
            return ctx.top_dump;
        }
        const auto idx = static_cast<std::size_t>(layer);
        if (idx >= ctx.layer_dumps.size()) {
            return nullptr;
        }
        return ctx.layer_dumps[idx];
    }

    static std::vector<float> download_tensor_as_float(const Tensor& t, std::size_t active_rows) {
        const std::size_t total_rows = (t.shape().rank() >= 1u) ? t.shape()[0] : 1u;
        const std::size_t rows = std::min(active_rows, total_rows);
        const std::size_t row_elems = (total_rows > 0u) ? (t.numel() / total_rows) : 0u;
        const std::size_t elems = rows * row_elems;
        Stream& comp = t.device().compute_stream();
        comp.synchronize();
        if (t.dtype() == DataType::F32) {
            std::vector<float> host(elems);
            Tensor slice = t.view(0u, Shape{elems}, DataType::F32);
            copy_to_host(comp, slice, std::as_writable_bytes(std::span<float>{host}), true);
            return host;
        }
        if (t.dtype() == DataType::BF16) {
            std::vector<std::uint16_t> raw(elems);
            Tensor slice = t.view(0u, Shape{elems}, DataType::BF16);
            copy_to_host(comp, slice, std::as_writable_bytes(std::span<std::uint16_t>{raw}), true);
            return bf16_to_float_vec(raw);
        }
        throw std::invalid_argument("RefCompareDriver: unsupported float tensor dtype");
    }

    static void upload_float_to_tensor(Tensor& t, std::span<const float> src, std::size_t active_rows) {
        const std::size_t total_rows = (t.shape().rank() >= 1u) ? t.shape()[0] : 1u;
        const std::size_t rows = std::min(active_rows, total_rows);
        const std::size_t row_elems = (total_rows > 0u) ? (t.numel() / total_rows) : 0u;
        const std::size_t elems = rows * row_elems;
        if (src.size() != elems) {
            throw std::invalid_argument(
                "RefCompareDriver::upload_float_to_tensor: element count mismatch (" + std::to_string(src.size()) +
                " vs " + std::to_string(elems) + ")");
        }
        Stream& comp = t.device().compute_stream();
        if (t.dtype() == DataType::F32) {
            Tensor slice = t.view(0u, Shape{elems}, DataType::F32);
            copy_to_device(comp, std::as_bytes(src), slice);
        } else if (t.dtype() == DataType::BF16) {
            std::vector<std::uint16_t> raw(elems);
            for (std::size_t i = 0; i < elems; ++i) {
                raw[i] = float_to_bf16_rne(src[i]);
            }
            Tensor slice = t.view(0u, Shape{elems}, DataType::BF16);
            copy_to_device(comp, std::as_bytes(std::span<const std::uint16_t>{raw}), slice);
        } else {
            throw std::invalid_argument("RefCompareDriver::upload_float_to_tensor: unsupported dtype");
        }
        comp.synchronize();
    }

    static std::vector<float> read_dump_rows_as_float(
        const RefDump& dump, const std::string& name, std::size_t row_offset, std::size_t rows) {
        const auto& sh = dump.shape(name);
        if (sh.empty()) {
            return {};
        }
        const auto total_rows = static_cast<std::size_t>(sh[0]);
        if (row_offset + rows > total_rows) {
            throw std::out_of_range(
                dump.path().string() + ": tensor " + name + " slice [" + std::to_string(row_offset) + ", " +
                std::to_string(row_offset + rows) + ") exceeds rows " + std::to_string(total_rows));
        }
        std::size_t row_elems = 1u;
        for (std::size_t d = 1; d < sh.size(); ++d) {
            row_elems *= static_cast<std::size_t>(sh[d]);
        }
        const std::size_t start = row_offset * row_elems;
        const std::size_t count = rows * row_elems;
        const std::string& dt = dump.dtype(name);
        if (dt == "F32") {
            auto s = dump.data<float>(name);
            return std::vector<float>(
                s.begin() + static_cast<std::ptrdiff_t>(start), s.begin() + static_cast<std::ptrdiff_t>(start + count));
        }
        if (dt == "BF16") {
            auto s = dump.data<std::uint16_t>(name);
            return bf16_to_float_vec(s.subspan(start, count));
        }
        throw std::invalid_argument(dump.path().string() + ": tensor " + name + " is not F32/BF16 (" + dt + ")");
    }

    [[nodiscard]] model::DebugTapHook make_hook() {
        model::DebugTapHook hook;
        hook.on_point = [this](int layer, std::string_view point, const Tensor& t) { observe_point(layer, point, t); };
        hook.on_point_mut = [this](int layer, std::string_view point, Tensor& t) { inject_point(layer, point, t); };
        return hook;
    }

    void observe_point(int layer, std::string_view point, const Tensor& t) {
        if (!ctx.observe_enabled) {
            return;
        }
        if (ctx.skip_point && ctx.skip_point(layer, point)) {
            return;
        }
        if (ctx.skip_observe && ctx.skip_observe(layer, point)) {
            return;
        }
        if (ctx.active_rows == 0u) {
            return;
        }

        // Accumulate tiled indexer.score even when this layer's dump omits indexer.score,
        // so downstream attn.topk and indexer.candidates tie-checks resolve this index source's scores.
        if (point == "indexer.score") {
            observe_indexer_score_tile(layer, t);
            return;
        }

        const RefDump* dump = dump_for_layer(layer);
        if (dump == nullptr) {
            return;
        }
        const std::string pname(point);
        if (!dump->has(pname)) {
            return;
        }
        const auto& gshape = dump->shape(pname);
        if (gshape.empty()) {
            throw std::runtime_error(
                dump->path().string() + ": L" + std::to_string(layer) + "." + pname + " has empty shape");
        }

        if (point == "router.picks") {
            observe_router_picks(layer, *dump, t);
            return;
        }
        if (point == "attn.topk") {
            observe_attn_topk(layer, *dump, t);
            return;
        }
        if (point == "indexer.candidates") {
            observe_indexer_candidates(layer, *dump, t);
            return;
        }

        const std::string& gdt = dump->dtype(pname);
        if (gdt != "F32" && gdt != "BF16") {
            return;
        }

        if (is_ratio2_compressed_point(layer, point)) {
            observe_ratio2_float(layer, pname, *dump, t);
            return;
        }

        const std::size_t rows = ctx.active_rows;
        const std::size_t total_rows = effective_total_local_rows();
        const auto golden_total_rows = static_cast<std::size_t>(gshape[0]);
        if (ctx.golden_row_offset + rows > golden_total_rows) {
            throw std::runtime_error(
                dump->path().string() + ": L" + std::to_string(layer) + "." + pname + " golden row slice [" +
                std::to_string(ctx.golden_row_offset) + ", " + std::to_string(ctx.golden_row_offset + rows) +
                ") exceeds golden rows " + std::to_string(golden_total_rows));
        }
        if (t.shape().rank() < 1u || t.shape()[0] < total_rows) {
            throw std::runtime_error(
                dump->path().string() + ": L" + std::to_string(layer) + "." + pname + " device tensor rows (" +
                std::to_string(t.shape().rank() >= 1u ? t.shape()[0] : 0u) + ") < total_local_rows (" +
                std::to_string(total_rows) + ")");
        }

        std::vector<float> full_actual = download_tensor_as_float(t, total_rows);
        const std::size_t row_elems = full_actual.size() / total_rows;
        std::vector<float> actual;
        if (ctx.local_row_offset == 0u && total_rows == rows) {
            actual = std::move(full_actual);
        } else {
            const auto beg = full_actual.begin() + static_cast<std::ptrdiff_t>(ctx.local_row_offset * row_elems);
            actual.assign(beg, beg + static_cast<std::ptrdiff_t>(rows * row_elems));
        }
        if (ctx.transform_actual_float) {
            actual = ctx.transform_actual_float(layer, point, actual);
        }
        const std::vector<float> golden = read_dump_rows_as_float(*dump, pname, ctx.golden_row_offset, rows);
        if (actual.size() != golden.size()) {
            throw std::runtime_error(
                dump->path().string() + ": L" + std::to_string(layer) + "." + pname + " element count mismatch (" +
                std::to_string(actual.size()) + " actual vs " + std::to_string(golden.size()) + " golden)");
        }

        PointComparison pc;
        pc.layer = layer;
        pc.point = pname;
        pc.rel_l2_val = rel_l2(actual, golden);
        pc.max_abs_val = max_abs(actual, golden);
        pc.cosine_val = cosine_sim(actual, golden);
        record_result(std::move(pc));
    }

    void inject_point(int layer, std::string_view point, Tensor& t) {
        if (ctx.custom_inject && ctx.custom_inject(layer, point, t)) {
            return;
        }
        const bool is_engram = ctx.is_engram_layer ? ctx.is_engram_layer(layer) : false;
        if (!should_inject_point(mode, layer, point, is_engram)) {
            return;
        }
        if (ctx.skip_point && ctx.skip_point(layer, point)) {
            return;
        }
        if (point == "indexer.score") {
            return;  // tiled intermediate; Chain injects indexer.candidates and attn.topk directly
        }
        if (ctx.active_rows == 0u) {
            return;
        }
        const RefDump* dump = dump_for_layer(layer);
        if (dump == nullptr) {
            return;
        }
        const std::string pname(point);
        if (!dump->has(pname)) {
            return;
        }
        const auto& gshape = dump->shape(pname);
        if (gshape.empty()) {
            throw std::runtime_error(
                dump->path().string() + ": L" + std::to_string(layer) + "." + pname + " has empty shape");
        }

        if (point == "router.picks") {
            inject_router_picks(layer, *dump, t);
            return;
        }
        if (point == "attn.topk") {
            inject_attn_topk(layer, *dump, t);
            return;
        }
        if (point == "indexer.candidates") {
            inject_indexer_candidates(layer, *dump, t);
            return;
        }

        const std::string& gdt = dump->dtype(pname);
        if (gdt != "F32" && gdt != "BF16") {
            return;
        }

        if (is_ratio2_compressed_point(layer, point)) {
            inject_ratio2_float(layer, pname, *dump, t);
            return;
        }

        const std::size_t rows = ctx.active_rows;
        const std::size_t total_rows = effective_total_local_rows();
        const auto golden_total_rows = static_cast<std::size_t>(gshape[0]);
        if (ctx.golden_row_offset + rows > golden_total_rows) {
            throw std::runtime_error(
                dump->path().string() + ": L" + std::to_string(layer) + "." + pname + " golden row slice [" +
                std::to_string(ctx.golden_row_offset) + ", " + std::to_string(ctx.golden_row_offset + rows) +
                ") exceeds golden rows " + std::to_string(golden_total_rows));
        }
        if (t.shape().rank() < 1u || t.shape()[0] < total_rows) {
            throw std::runtime_error(
                dump->path().string() + ": L" + std::to_string(layer) + "." + pname + " device tensor rows (" +
                std::to_string(t.shape().rank() >= 1u ? t.shape()[0] : 0u) + ") < total_local_rows (" +
                std::to_string(total_rows) + ")");
        }

        std::vector<float> golden = read_dump_rows_as_float(*dump, pname, ctx.golden_row_offset, rows);
        if (ctx.transform_golden_inject) {
            golden = ctx.transform_golden_inject(layer, point, golden);
        }
        if (ctx.local_row_offset == 0u && total_rows == rows) {
            upload_float_to_tensor(t, golden, rows);
            return;
        }
        std::vector<float> host = download_tensor_as_float(t, total_rows);
        const std::size_t row_elems = host.size() / total_rows;
        if (golden.size() != rows * row_elems) {
            throw std::runtime_error(
                dump->path().string() + ": L" + std::to_string(layer) + "." + pname + " inject element mismatch (" +
                std::to_string(golden.size()) + " vs " + std::to_string(rows * row_elems) + ")");
        }
        std::memcpy(host.data() + ctx.local_row_offset * row_elems, golden.data(), golden.size() * sizeof(float));
        upload_float_to_tensor(t, host, total_rows);
    }

    // Overwrite KvCache compressed_kv and index_k pools with golden cache.compress_kv and
    // cache.index_k on all ranks (used in PerLayer mode after each KV source layer completes).
    // When decode_step_pos is provided and cache.* tensors are absent (single-row decode dumps),
    // falls back to writing attn.compress_kv and indexer.k at the appropriate compressed row index.
    static void inject_per_layer_kv_caches(
        int kv_source_layer,
        const RefDump& layer_dump,
        model::KvCache& kv_cache,
        int world_size,
        std::vector<model::KvCacheScratch>& scratches,
        const std::function<std::vector<float>(const std::vector<float>&)>& pad_compress_kv = {},
        const std::function<std::vector<float>(const std::vector<float>&)>& pad_index_k = {},
        std::optional<std::int64_t> decode_step_pos = std::nullopt) {
        const auto& table = kv_cache.layer_table();
        const int kv_group = table[kv_source_layer].kv_group;
        if (kv_group < 0) {
            return;
        }
        const auto hd = static_cast<std::size_t>(table.args().head_dim);
        const auto id = static_cast<std::size_t>(table.args().index_head_dim);

        auto write_rows = [&](const std::string& key,
                              std::size_t target_dim,
                              const std::function<std::vector<float>(const std::vector<float>&)>& pad_fn,
                              bool is_index_k,
                              std::optional<std::int32_t> single_row_id) {
            if (!layer_dump.has(key)) {
                return;
            }
            const auto& sh = layer_dump.shape(key);
            if (sh.size() != 2u || sh[0] <= 0) {
                return;
            }
            const auto n_rows = static_cast<std::size_t>(sh[0]);
            if (single_row_id.has_value() && n_rows != 1u) {
                return;
            }
            std::vector<float> vals = read_dump_rows_as_float(layer_dump, key, 0u, n_rows);
            if (pad_fn) {
                vals = pad_fn(vals);
            }
            if (vals.size() != n_rows * target_dim) {
                throw std::runtime_error(
                    layer_dump.path().string() + ": " + key + " element count (" + std::to_string(vals.size()) +
                    ") != n_rows * target_dim (" + std::to_string(n_rows * target_dim) + ")");
            }
            std::vector<std::uint16_t> bf16(vals.size());
            for (std::size_t i = 0; i < vals.size(); ++i) {
                bf16[i] = float_to_bf16_rne(vals[i]);
            }
            std::vector<std::int32_t> row_ids(n_rows);
            if (single_row_id.has_value()) {
                row_ids[0] = *single_row_id;
            } else {
                for (std::size_t i = 0; i < n_rows; ++i) {
                    row_ids[i] = static_cast<std::int32_t>(i);
                }
            }
            for (int r = 0; r < world_size; ++r) {
                Tensor pool = is_index_k ? kv_cache.index_k(r, kv_source_layer) : kv_cache.compressed_kv(r, kv_group);
                Device& dev = pool.device();
                Stream& comp = dev.compute_stream();
                // Write in chunks bounded by the matching compact scratch capacity (in Bf16Debug, scratch is empty).
                const auto& scratch = scratches[static_cast<std::size_t>(r)];
                const Tensor& packed_ref = is_index_k ? scratch.index_k_packed : scratch.compressed_packed;
                const std::size_t max_chunk =
                    (packed_ref.shape().rank() >= 1u && packed_ref.shape()[0] > 0u) ? packed_ref.shape()[0] : n_rows;
                for (std::size_t off = 0; off < n_rows; off += max_chunk) {
                    const std::size_t cnt = std::min(max_chunk, n_rows - off);
                    Tensor src_dev = create_device_tensor(Shape{cnt, target_dim}, DataType::BF16, dev);
                    Tensor ids_dev = create_device_tensor(Shape{cnt}, DataType::I32, dev);
                    copy_to_device(
                        comp,
                        std::as_bytes(std::span<const std::uint16_t>{bf16.data() + off * target_dim, cnt * target_dim}),
                        src_dev);
                    copy_to_device(
                        comp, std::as_bytes(std::span<const std::int32_t>{row_ids.data() + off, cnt}), ids_dev);
                    if (is_index_k) {
                        kv_cache.write_index_k(
                            r, kv_source_layer, src_dev, ids_dev, 0, scratches[static_cast<std::size_t>(r)], &comp);
                    } else {
                        kv_cache.write_compressed_kv(
                            r, kv_source_layer, src_dev, ids_dev, 0, scratches[static_cast<std::size_t>(r)], &comp);
                    }
                    comp.synchronize();
                }
            }
        };

        if (layer_dump.has("cache.compress_kv") || layer_dump.has("cache.index_k")) {
            write_rows("cache.compress_kv", hd, pad_compress_kv, false, std::nullopt);
            write_rows("cache.index_k", id, pad_index_k, true, std::nullopt);
        } else if (decode_step_pos.has_value()) {
            const int ratio = table[kv_source_layer].compress_ratio;
            const auto row_idx = static_cast<std::int32_t>((ratio == 2) ? (*decode_step_pos / 2) : *decode_step_pos);
            write_rows("attn.compress_kv", hd, pad_compress_kv, false, row_idx);
            write_rows("indexer.k", id, pad_index_k, true, row_idx);
        }
    }

private:
    void record_result(PointComparison pc) {
        results.push_back(std::move(pc));
        if (ctx.on_comparison) {
            ctx.on_comparison(results.back());
        }
    }

    [[nodiscard]] bool is_ratio2_compressed_point(int layer, std::string_view point) const {
        if (layer < 0 || !ctx.compress_ratio_for_layer) {
            return false;
        }
        if (ctx.compress_ratio_for_layer(layer) != 2) {
            return false;
        }
        return point == "attn.latent" || point == "indexer.k" || point == "attn.compress_kv";
    }

    void observe_indexer_score_tile(int layer, const Tensor& t) {
        if (t.shape().rank() != 2u) {
            throw std::runtime_error(
                "RefCompareDriver: L" + std::to_string(layer) + ".indexer.score tensor must be rank 2");
        }
        const std::size_t total_rows = effective_total_local_rows();
        const std::size_t tr = t.shape()[0];
        const std::size_t cols = t.shape()[1];
        std::size_t& cursor = indexer_score_row_cursor[layer];
        if (cursor >= total_rows) {
            cursor = 0u;
        }
        const std::size_t r0 = cursor;
        cursor += tr;

        auto& entry = cached_indexer_scores[layer];
        if (r0 == 0u) {
            entry.first = cols;
            entry.second.assign(total_rows * cols, 0.0f);
        } else if (entry.first != cols) {
            throw std::runtime_error(
                "RefCompareDriver: L" + std::to_string(layer) + ".indexer.score tile column mismatch (" +
                std::to_string(cols) + " vs " + std::to_string(entry.first) + ")");
        }

        const std::vector<float> tile_vals = download_tensor_as_float(t, tr);
        const std::size_t copy_r = std::min(tr, total_rows - std::min(r0, total_rows));
        if (copy_r > 0u) {
            std::memcpy(entry.second.data() + r0 * cols, tile_vals.data(), copy_r * cols * sizeof(float));
        }

        if (cursor >= total_rows) {
            const RefDump* dump = dump_for_layer(layer);
            if (dump != nullptr && dump->has("indexer.score")) {
                const auto& gshape = dump->shape("indexer.score");
                if (gshape.size() != 2u) {
                    throw std::runtime_error(
                        dump->path().string() + ": L" + std::to_string(layer) + ".indexer.score must be rank 2");
                }
                const auto g_rows = static_cast<std::size_t>(gshape[0]);
                const auto g_cols = static_cast<std::size_t>(gshape[1]);
                if (g_cols != cols || ctx.golden_row_offset + ctx.active_rows > g_rows) {
                    throw std::runtime_error(
                        dump->path().string() + ": L" + std::to_string(layer) + ".indexer.score shape mismatch ([" +
                        std::to_string(ctx.active_rows) + ", " + std::to_string(cols) + "] vs golden [" +
                        std::to_string(g_rows) + ", " + std::to_string(g_cols) + "])");
                }
                const std::span<const float> actual_ov{
                    entry.second.data() + ctx.local_row_offset * cols, ctx.active_rows * cols};
                const std::vector<float> golden =
                    read_dump_rows_as_float(*dump, "indexer.score", ctx.golden_row_offset, ctx.active_rows);
                PointComparison pc;
                pc.layer = layer;
                pc.point = "indexer.score";
                pc.rel_l2_val = rel_l2(actual_ov, golden);
                pc.max_abs_val = max_abs(actual_ov, golden);
                pc.cosine_val = cosine_sim(actual_ov, golden);
                record_result(std::move(pc));
            }
        }
    }

    void observe_ratio2_float(int layer, const std::string& pname, const RefDump& dump, const Tensor& t) {
        const auto& gshape = dump.shape(pname);
        const auto g_rows = static_cast<std::size_t>(gshape[0]);
        const std::size_t total_rows = effective_total_local_rows();
        if (t.shape().rank() < 1u || t.shape()[0] < total_rows) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + "." + pname + " device tensor rows < " +
                std::to_string(total_rows));
        }

        std::size_t odd_count = 0u;
        for (std::size_t r = 0; r < ctx.active_rows; ++r) {
            const std::size_t lr = ctx.local_row_offset + r;
            if ((ctx.step_start_pos + static_cast<std::int64_t>(lr)) % 2 == 1) {
                ++odd_count;
            }
        }
        if (odd_count == 0u) {
            if (g_rows != 0u && ctx.local_row_offset == 0u && ctx.golden_row_offset == 0u) {
                throw std::runtime_error(
                    dump.path().string() + ": L" + std::to_string(layer) + "." + pname +
                    " expected 0 golden rows, got " + std::to_string(g_rows));
            }
            return;
        }
        if (odd_count > g_rows) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + "." + pname + " odd row count (" +
                std::to_string(odd_count) + ") exceeds golden rows (" + std::to_string(g_rows) + ")");
        }

        const std::vector<float> full_actual = download_tensor_as_float(t, total_rows);
        const std::size_t row_elems = full_actual.size() / total_rows;
        std::vector<float> odd_actual;
        odd_actual.reserve(odd_count * row_elems);
        for (std::size_t r = 0; r < ctx.active_rows; ++r) {
            const std::size_t lr = ctx.local_row_offset + r;
            if ((ctx.step_start_pos + static_cast<std::int64_t>(lr)) % 2 == 1) {
                const auto beg = full_actual.begin() + static_cast<std::ptrdiff_t>(lr * row_elems);
                odd_actual.insert(odd_actual.end(), beg, beg + static_cast<std::ptrdiff_t>(row_elems));
            }
        }
        if (ctx.transform_actual_float) {
            odd_actual = ctx.transform_actual_float(layer, pname, odd_actual);
        }
        const std::vector<float> golden = read_dump_rows_as_float(dump, pname, 0u, odd_count);
        if (odd_actual.size() != golden.size()) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + "." + pname + " ratio-2 element mismatch (" +
                std::to_string(odd_actual.size()) + " actual vs " + std::to_string(golden.size()) + " golden)");
        }

        PointComparison pc;
        pc.layer = layer;
        pc.point = pname;
        pc.rel_l2_val = rel_l2(odd_actual, golden);
        pc.max_abs_val = max_abs(odd_actual, golden);
        pc.cosine_val = cosine_sim(odd_actual, golden);
        record_result(std::move(pc));
    }

    void inject_ratio2_float(int layer, const std::string& pname, const RefDump& dump, Tensor& t) {
        const auto& gshape = dump.shape(pname);
        const auto g_rows = static_cast<std::size_t>(gshape[0]);
        const std::size_t total_rows = effective_total_local_rows();
        if (t.shape().rank() < 1u || t.shape()[0] < total_rows) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + "." + pname + " device tensor rows < " +
                std::to_string(total_rows));
        }

        std::size_t odd_count = 0u;
        for (std::size_t r = 0; r < ctx.active_rows; ++r) {
            const std::size_t lr = ctx.local_row_offset + r;
            if ((ctx.step_start_pos + static_cast<std::int64_t>(lr)) % 2 == 1) {
                ++odd_count;
            }
        }
        if (odd_count == 0u) {
            return;
        }
        if (odd_count > g_rows) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + "." + pname + " ratio-2 inject odd rows (" +
                std::to_string(odd_count) + ") exceeds golden rows (" + std::to_string(g_rows) + ")");
        }

        std::vector<float> golden = read_dump_rows_as_float(dump, pname, 0u, odd_count);
        if (ctx.transform_golden_inject) {
            golden = ctx.transform_golden_inject(layer, pname, golden);
        }
        const std::size_t row_elems = t.numel() / t.shape()[0];
        if (golden.size() != odd_count * row_elems) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + "." + pname + " ratio-2 inject mismatch (" +
                std::to_string(golden.size()) + " vs " + std::to_string(odd_count * row_elems) + ")");
        }
        std::vector<float> host = (ctx.local_row_offset == 0u && total_rows == ctx.active_rows)
                                      ? std::vector<float>(total_rows * row_elems, 0.0f)
                                      : download_tensor_as_float(t, total_rows);
        std::size_t gi = 0u;
        for (std::size_t r = 0; r < ctx.active_rows; ++r) {
            const std::size_t lr = ctx.local_row_offset + r;
            if ((ctx.step_start_pos + static_cast<std::int64_t>(lr)) % 2 == 1) {
                std::memcpy(host.data() + lr * row_elems, golden.data() + gi * row_elems, row_elems * sizeof(float));
                ++gi;
            }
        }
        upload_float_to_tensor(t, host, total_rows);
    }

    void observe_router_picks(int layer, const RefDump& dump, const Tensor& t) {
        const auto& gshape = dump.shape("router.picks");
        const std::size_t rows = ctx.active_rows;
        const std::size_t total_rows = effective_total_local_rows();
        if (gshape.size() != 2u || ctx.golden_row_offset + rows > static_cast<std::size_t>(gshape[0])) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".router.picks golden shape/row mismatch");
        }
        const auto k = static_cast<std::size_t>(gshape[1]);
        if (t.shape().rank() != 2u || t.shape()[0] < total_rows || t.shape()[1] != k) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".router.picks device tensor shape mismatch");
        }
        std::vector<std::int32_t> actual(total_rows * k);
        Stream& comp = t.device().compute_stream();
        comp.synchronize();
        Tensor slice = t.view(0u, Shape{total_rows * k}, DataType::I32);
        copy_to_host(comp, slice, std::as_writable_bytes(std::span<std::int32_t>{actual}), true);

        const auto g_i64 = dump.data<std::int64_t>("router.picks");
        const bool has_scores = dump.has("router.scores");
        std::span<const float> scores_all{};
        std::size_t n_experts = 0;
        if (has_scores) {
            scores_all = dump.data<float>("router.scores");
            n_experts = static_cast<std::size_t>(dump.shape("router.scores")[1]);
        }

        PointComparison pc;
        pc.layer = layer;
        pc.point = "router.picks";
        pc.is_set = true;
        pc.set_rows = rows;
        std::vector<std::int32_t> g_row(k);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t lr = ctx.local_row_offset + r;
            const std::size_t gr = ctx.golden_row_offset + r;
            for (std::size_t j = 0; j < k; ++j) {
                g_row[j] = static_cast<std::int32_t>(g_i64[gr * k + j]);
            }
            const std::span<const std::int32_t> a_row{actual.data() + lr * k, k};
            std::span<const float> s_row{};
            if (has_scores && (gr + 1u) * n_experts <= scores_all.size()) {
                s_row = scores_all.subspan(gr * n_experts, n_experts);
            }
            const auto chk = topk_check_mod_ties(a_row, g_row, s_row, has_scores ? tie_tol : 0.0f);
            if (!chk.exact) {
                ++pc.set_unequal;
            }
            if (!chk.equal) {
                ++pc.set_untied;
                if (std::isfinite(chk.max_gap)) {
                    pc.set_max_gap = std::max(pc.set_max_gap, chk.max_gap);
                }
            }
        }
        record_result(std::move(pc));
    }

    void inject_router_picks(int layer, const RefDump& dump, Tensor& t) {
        const auto& gshape = dump.shape("router.picks");
        const std::size_t rows = ctx.active_rows;
        const std::size_t total_rows = effective_total_local_rows();
        if (gshape.size() != 2u || ctx.golden_row_offset + rows > static_cast<std::size_t>(gshape[0])) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".router.picks golden shape/row mismatch");
        }
        const auto k = static_cast<std::size_t>(gshape[1]);
        if (t.shape().rank() != 2u || t.shape()[0] < total_rows || t.shape()[1] != k) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".router.picks device tensor shape mismatch");
        }
        const auto g_i64 = dump.data<std::int64_t>("router.picks");
        std::vector<std::int32_t> host(total_rows * k);
        Stream& comp = t.device().compute_stream();
        Tensor slice = t.view(0u, Shape{total_rows * k}, DataType::I32);
        if (ctx.local_row_offset > 0u || total_rows > rows) {
            comp.synchronize();
            copy_to_host(comp, slice, std::as_writable_bytes(std::span<std::int32_t>{host}), true);
        }
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t lr = ctx.local_row_offset + r;
            const std::size_t gr = ctx.golden_row_offset + r;
            for (std::size_t j = 0; j < k; ++j) {
                host[lr * k + j] = static_cast<std::int32_t>(g_i64[gr * k + j]);
            }
        }
        copy_to_device(comp, std::as_bytes(std::span<const std::int32_t>{host}), slice);
        comp.synchronize();
    }

    void observe_attn_topk(int layer, const RefDump& dump, const Tensor& t) {
        const auto& gshape = dump.shape("attn.topk");
        const std::size_t rows = ctx.active_rows;
        const std::size_t total_rows = effective_total_local_rows();
        if (gshape.size() != 2u || ctx.golden_row_offset + rows > static_cast<std::size_t>(gshape[0])) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".attn.topk golden shape/row mismatch");
        }
        if (t.shape().rank() != 2u || t.shape()[0] < total_rows) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".attn.topk device tensor shape mismatch");
        }
        const auto a_cols = t.shape()[1];
        const auto g_cols = static_cast<std::size_t>(gshape[1]);
        if (a_cols < ctx.amiom_window_cols || g_cols < ctx.golden_window_cols) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".attn.topk column count smaller than window");
        }
        const bool a_has_comp = a_cols > ctx.amiom_window_cols;
        const bool g_has_comp = g_cols > ctx.golden_window_cols;
        if (a_has_comp != g_has_comp) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) +
                ".attn.topk compressed-column presence mismatch");
        }

        std::vector<std::int32_t> actual(total_rows * a_cols);
        Stream& comp = t.device().compute_stream();
        comp.synchronize();
        Tensor slice = t.view(0u, Shape{total_rows * a_cols}, DataType::I32);
        copy_to_host(comp, slice, std::as_writable_bytes(std::span<std::int32_t>{actual}), true);

        const auto g_i32 = dump.data<std::int32_t>("attn.topk");
        const std::int32_t a_off = ctx.amiom_window_offset_for_layer ? ctx.amiom_window_offset_for_layer(layer) : 0;
        const std::int32_t g_off = ctx.golden_window_offset;

        // Score lookup: resolve layer's index_source (layers may reuse an earlier index source).
        const int idx_src = ctx.index_source_for_layer ? ctx.index_source_for_layer(layer) : layer;
        const std::vector<float>* score_buf = nullptr;
        std::size_t score_cols = 0;
        std::span<const float> dump_scores{};
        if (a_has_comp) {
            if (const auto it = cached_indexer_scores.find(idx_src); it != cached_indexer_scores.end()) {
                score_cols = it->second.first;
                score_buf = &it->second.second;
            } else {
                const RefDump* src_dump = dump_for_layer(idx_src);
                if (src_dump != nullptr && src_dump->has("indexer.score")) {
                    dump_scores = src_dump->data<float>("indexer.score");
                    score_cols = static_cast<std::size_t>(src_dump->shape("indexer.score")[1]);
                }
            }
        }

        PointComparison pc;
        pc.layer = layer;
        pc.point = "attn.topk";
        pc.is_set = true;
        pc.set_rows = rows;
        std::vector<std::int64_t> a_win;
        std::vector<std::int64_t> g_win;
        std::vector<std::int32_t> a_comp;
        std::vector<std::int32_t> g_comp;
        const auto ring_slots = static_cast<std::int64_t>(ctx.amiom_window_ring_slots);
        const auto win_mod = static_cast<std::int64_t>(ctx.amiom_window_cols);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t lr = ctx.local_row_offset + r;
            const std::size_t gr = ctx.golden_row_offset + r;
            const std::int64_t pos = ctx.step_start_pos + static_cast<std::int64_t>(lr);

            // Verify window columns [0, W) parity (exact multiset of canonical token positions).
            a_win.clear();
            for (std::size_t c = 0; c < ctx.amiom_window_cols; ++c) {
                const std::int32_t v = actual[lr * a_cols + c];
                if (v >= 0) {
                    if (ring_slots > 0) {
                        const std::int64_t slot = static_cast<std::int64_t>(v) - ctx.amiom_window_ring_base;
                        if (slot < 0 || slot >= ring_slots) {
                            a_win.push_back(-2);
                        } else {
                            const std::int64_t diff = ((pos - slot) % ring_slots + ring_slots) % ring_slots;
                            a_win.push_back(pos - diff);
                        }
                    } else {
                        a_win.push_back(static_cast<std::int64_t>(v));
                    }
                }
            }
            g_win.clear();
            for (std::size_t c = 0; c < ctx.golden_window_cols; ++c) {
                const std::int32_t v = g_i32[gr * g_cols + c];
                if (v >= 0) {
                    if (ring_slots > 0 && win_mod > 0) {
                        const std::int64_t diff = ((pos - static_cast<std::int64_t>(v)) % win_mod + win_mod) % win_mod;
                        g_win.push_back(pos - diff);
                    } else {
                        g_win.push_back(static_cast<std::int64_t>(v));
                    }
                }
            }
            std::sort(a_win.begin(), a_win.end());
            std::sort(g_win.begin(), g_win.end());
            const bool win_ok = (a_win == g_win);

            TopkCheckResult chk{.equal = true, .exact = true, .max_gap = 0.0, .score_scale = 0.0};
            if (a_has_comp) {
                a_comp.clear();
                for (std::size_t c = ctx.amiom_window_cols; c < a_cols; ++c) {
                    const std::int32_t v = actual[lr * a_cols + c];
                    if (v >= 0) {
                        a_comp.push_back(v - a_off);
                    }
                }
                g_comp.clear();
                for (std::size_t c = ctx.golden_window_cols; c < g_cols; ++c) {
                    const std::int32_t v = g_i32[gr * g_cols + c];
                    if (v >= 0) {
                        g_comp.push_back(v - g_off);
                    }
                }
                std::span<const float> s_row{};
                if (score_buf != nullptr && (lr + 1u) * score_cols <= score_buf->size()) {
                    s_row = std::span<const float>{score_buf->data() + lr * score_cols, score_cols};
                } else if (!dump_scores.empty() && (gr + 1u) * score_cols <= dump_scores.size()) {
                    s_row = dump_scores.subspan(gr * score_cols, score_cols);
                }
                chk = topk_check_mod_ties(a_comp, g_comp, s_row, tie_tol);
            }

            if (!win_ok || !chk.exact) {
                ++pc.set_unequal;
            }
            if (!win_ok || !chk.equal) {
                ++pc.set_untied;
                if (std::isfinite(chk.max_gap)) {
                    pc.set_max_gap = std::max(pc.set_max_gap, chk.max_gap);
                }
            }
        }
        record_result(std::move(pc));
    }

    void inject_attn_topk(int layer, const RefDump& dump, Tensor& t) {
        const auto& gshape = dump.shape("attn.topk");
        const std::size_t rows = ctx.active_rows;
        const std::size_t total_rows = effective_total_local_rows();
        if (gshape.size() != 2u || ctx.golden_row_offset + rows > static_cast<std::size_t>(gshape[0])) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".attn.topk golden shape/row mismatch");
        }
        if (t.shape().rank() != 2u || t.shape()[0] < total_rows) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".attn.topk device tensor shape mismatch");
        }
        const auto a_cols = t.shape()[1];
        const auto g_cols = static_cast<std::size_t>(gshape[1]);
        if (a_cols < ctx.amiom_window_cols || g_cols < ctx.golden_window_cols) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".attn.topk column count smaller than window");
        }
        if (a_cols == ctx.amiom_window_cols || g_cols == ctx.golden_window_cols) {
            return;  // window-only layer
        }
        std::vector<std::int32_t> host(total_rows * a_cols);
        Stream& comp = t.device().compute_stream();
        comp.synchronize();
        Tensor slice = t.view(0u, Shape{total_rows * a_cols}, DataType::I32);
        copy_to_host(comp, slice, std::as_writable_bytes(std::span<std::int32_t>{host}), true);

        const auto g_i32 = dump.data<std::int32_t>("attn.topk");
        const std::int32_t a_off = ctx.amiom_window_offset_for_layer ? ctx.amiom_window_offset_for_layer(layer) : 0;
        const std::int32_t g_off = ctx.golden_window_offset;
        const std::size_t g_comp_cols = g_cols - ctx.golden_window_cols;
        const std::size_t a_comp_cols = a_cols - ctx.amiom_window_cols;
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t lr = ctx.local_row_offset + r;
            const std::size_t gr = ctx.golden_row_offset + r;
            for (std::size_t c = a_comp_cols; c < g_comp_cols; ++c) {
                if (g_i32[gr * g_cols + ctx.golden_window_cols + c] >= 0) {
                    throw std::runtime_error(
                        dump.path().string() + ": L" + std::to_string(layer) +
                        ".attn.topk golden compressed columns exceed device capacity (" + std::to_string(g_comp_cols) +
                        " > " + std::to_string(a_comp_cols) + ")");
                }
            }
            for (std::size_t c = 0; c < a_comp_cols; ++c) {
                std::int32_t out_v = -1;
                if (c < g_comp_cols) {
                    const std::int32_t gv = g_i32[gr * g_cols + ctx.golden_window_cols + c];
                    if (gv >= 0) {
                        out_v = a_off + (gv - g_off);
                    }
                }
                host[lr * a_cols + ctx.amiom_window_cols + c] = out_v;
            }
        }
        copy_to_device(comp, std::as_bytes(std::span<const std::int32_t>{host}), slice);
        comp.synchronize();
    }

    void observe_indexer_candidates(int layer, const RefDump& dump, const Tensor& t) {
        const auto& gshape = dump.shape("indexer.candidates");
        const std::size_t rows = ctx.active_rows;
        const std::size_t total_rows = effective_total_local_rows();
        if (gshape.size() != 2u || ctx.golden_row_offset + rows > static_cast<std::size_t>(gshape[0])) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".indexer.candidates golden shape mismatch");
        }
        if (t.shape().rank() != 2u || t.shape()[0] < total_rows) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".indexer.candidates device shape mismatch");
        }
        const auto g_bool = dump.data<std::uint8_t>("indexer.candidates");
        const auto g_cols = static_cast<std::size_t>(gshape[1]);
        const std::size_t mask_words = t.shape()[1];
        const std::size_t blk_sz = ctx.candidate_block_size;
        const std::size_t num_blocks = (g_cols + blk_sz - 1u) / blk_sz;
        if (mask_words * 32u < num_blocks) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) +
                ".indexer.candidates device mask_words too small");
        }

        std::vector<std::uint32_t> words(total_rows * mask_words);
        Stream& comp = t.device().compute_stream();
        comp.synchronize();
        Tensor slice = t.view(0u, Shape{total_rows * mask_words}, DataType::U32);
        copy_to_host(comp, slice, std::as_writable_bytes(std::span<std::uint32_t>{words}), true);

        const auto sc_it = cached_indexer_scores.find(layer);
        const std::vector<float>* sc_buf = (sc_it != cached_indexer_scores.end()) ? &sc_it->second.second : nullptr;
        const std::size_t sc_cols = (sc_it != cached_indexer_scores.end()) ? sc_it->second.first : 0u;

        PointComparison pc;
        pc.layer = layer;
        pc.point = "indexer.candidates";
        pc.is_set = true;
        pc.set_rows = rows;

        std::size_t agree_bits = 0u;
        const std::size_t total_bits = rows * g_cols;
        std::vector<std::int32_t> a_blocks;
        std::vector<std::int32_t> g_blocks;
        std::vector<float> bmax(num_blocks);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t lr = ctx.local_row_offset + r;
            const std::size_t gr = ctx.golden_row_offset + r;
            for (std::size_t c = 0; c < g_cols; ++c) {
                const std::size_t b = c / blk_sz;
                const bool ab = ((words[lr * mask_words + (b / 32u)] >> (b % 32u)) & 1u) != 0u;
                const bool gb = g_bool[gr * g_cols + c] != 0u;
                if (ab == gb) {
                    ++agree_bits;
                }
            }

            a_blocks.clear();
            g_blocks.clear();
            for (std::size_t b = 0; b < num_blocks; ++b) {
                if (((words[lr * mask_words + (b / 32u)] >> (b % 32u)) & 1u) != 0u) {
                    a_blocks.push_back(static_cast<std::int32_t>(b));
                }
                if (g_bool[gr * g_cols + b * blk_sz] != 0u) {
                    g_blocks.push_back(static_cast<std::int32_t>(b));
                }
            }
            const auto newest_pos = static_cast<std::size_t>(ctx.step_start_pos + static_cast<std::int64_t>(lr));
            const std::size_t newest_blk = std::min(newest_pos / blk_sz, num_blocks > 0u ? num_blocks - 1u : 0u);
            for (std::size_t b = 0; b < num_blocks; ++b) {
                if (b == newest_blk) {
                    bmax[b] = std::numeric_limits<float>::infinity();
                    continue;
                }
                float m = -std::numeric_limits<float>::infinity();
                if (sc_buf != nullptr && (lr + 1u) * sc_cols <= sc_buf->size()) {
                    const std::size_t c0 = b * blk_sz;
                    const std::size_t c1 = std::min(c0 + blk_sz, sc_cols);
                    for (std::size_t c = c0; c < c1; ++c) {
                        m = std::max(m, (*sc_buf)[lr * sc_cols + c]);
                    }
                }
                bmax[b] = m;
            }
            const auto chk = topk_check_mod_ties(a_blocks, g_blocks, bmax, tie_tol);
            if (!chk.exact) {
                ++pc.set_unequal;
            }
            if (!chk.equal) {
                ++pc.set_untied;
                if (std::isfinite(chk.max_gap)) {
                    pc.set_max_gap = std::max(pc.set_max_gap, chk.max_gap);
                }
            }
        }
        pc.set_agree_frac =
            (total_bits > 0u) ? (static_cast<double>(agree_bits) / static_cast<double>(total_bits)) : 1.0;
        record_result(std::move(pc));
    }

    void inject_indexer_candidates(int layer, const RefDump& dump, Tensor& t) {
        const auto& gshape = dump.shape("indexer.candidates");
        const std::size_t rows = ctx.active_rows;
        const std::size_t total_rows = effective_total_local_rows();
        if (gshape.size() != 2u || ctx.golden_row_offset + rows > static_cast<std::size_t>(gshape[0])) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".indexer.candidates golden shape mismatch");
        }
        if (t.shape().rank() != 2u || t.shape()[0] < total_rows) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) + ".indexer.candidates device shape mismatch");
        }
        const auto g_bool = dump.data<std::uint8_t>("indexer.candidates");
        const auto g_cols = static_cast<std::size_t>(gshape[1]);
        const std::size_t mask_words = t.shape()[1];
        const std::size_t blk_sz = ctx.candidate_block_size;
        const std::size_t num_blocks = (g_cols + blk_sz - 1u) / blk_sz;
        if (mask_words * 32u < num_blocks) {
            throw std::runtime_error(
                dump.path().string() + ": L" + std::to_string(layer) +
                ".indexer.candidates device mask_words too small");
        }

        std::vector<std::uint32_t> words(total_rows * mask_words, 0u);
        Stream& comp = t.device().compute_stream();
        Tensor slice = t.view(0u, Shape{total_rows * mask_words}, DataType::U32);
        if (ctx.local_row_offset > 0u || total_rows > rows) {
            comp.synchronize();
            copy_to_host(comp, slice, std::as_writable_bytes(std::span<std::uint32_t>{words}), true);
        }
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t lr = ctx.local_row_offset + r;
            const std::size_t gr = ctx.golden_row_offset + r;
            std::fill_n(words.data() + lr * mask_words, mask_words, 0u);
            for (std::size_t c = 0; c < g_cols; c += blk_sz) {
                if (g_bool[gr * g_cols + c] != 0u) {
                    const std::size_t b = c / blk_sz;
                    words[lr * mask_words + (b / 32u)] |= (1u << (b % 32u));
                }
            }
        }
        copy_to_device(comp, std::as_bytes(std::span<const std::uint32_t>{words}), slice);
        comp.synchronize();
    }
};

}  // namespace amiom::test
