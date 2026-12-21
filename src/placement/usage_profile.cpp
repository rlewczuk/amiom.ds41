// SPDX-License-Identifier: Apache-2.0

#include "amiom/placement/usage_profile.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <system_error>

namespace amiom::placement {

namespace {

constexpr std::size_t kHeaderBytes = 128;
constexpr const char* kModel = "DeepSeek-V4.1-Flash-1017";
// The source of a learned file written after refresh_80_20: its counts already hold the shipped prior.
constexpr const char* kLearnedWithShipped = "learned+shipped";

template <typename T>
T get(const std::vector<std::uint8_t>& b, std::size_t off) {
    T v;
    std::memcpy(&v, b.data() + off, sizeof(T));
    return v;
}

template <typename T>
void put(std::vector<std::uint8_t>& b, std::size_t off, T v) {
    std::memcpy(b.data() + off, &v, sizeof(T));
}

std::string text(const std::vector<std::uint8_t>& b, std::size_t off, std::size_t width) {
    std::string s(reinterpret_cast<const char*>(b.data() + off), width);
    return s.substr(0, s.find('\0'));
}

struct ProfileData {
    std::uint32_t k = 0;
    std::uint64_t tokens = 0;
    std::string model;
    std::string source;
    std::uint16_t layers = 0, experts = 0;  // the rows used
    std::vector<std::uint64_t> counts;      // rows 0…layers−1, layer-major
};

// The file at `path`, or the reason it is not a Usage Profile of `layers` × `experts` (0: the file's).
// nullopt with an empty reason: the file does not exist.
std::optional<ProfileData> read_profile(
    const std::filesystem::path& path, std::uint16_t want_layers, std::uint16_t want_experts, std::string& reason) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::error_code ec;
        reason = std::filesystem::exists(path, ec) ? "cannot open" : "";
        return std::nullopt;
    }
    const std::vector<std::uint8_t> b{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    if (f.bad()) {
        reason = "read error";
        return std::nullopt;
    }
    if (b.size() < kHeaderBytes) {
        reason = "shorter than the 128-byte header";
        return std::nullopt;
    }
    if (std::memcmp(b.data(), "TTIOM-UP", 8) != 0) {
        reason = "not a Usage Profile (magic)";
        return std::nullopt;
    }
    if (get<std::uint16_t>(b, 8) != 1) {
        reason = "unknown major version " + std::to_string(get<std::uint16_t>(b, 8));
        return std::nullopt;
    }
    const std::uint32_t header = get<std::uint32_t>(b, 12);
    const std::uint32_t layers = get<std::uint32_t>(b, 16);
    const std::uint32_t experts = get<std::uint32_t>(b, 20);
    if (header < kHeaderBytes || header % 8 != 0) {
        reason = "header_bytes " + std::to_string(header);
        return std::nullopt;
    }
    const std::uint32_t use_layers = want_layers == 0 ? layers : want_layers;
    const std::uint32_t use_experts = want_experts == 0 ? experts : want_experts;
    if (layers < use_layers || experts != use_experts || use_layers == 0 || use_layers > 0xffff || use_experts == 0 ||
        use_experts > 0x7fff) {
        reason = std::to_string(layers) + " x " + std::to_string(experts) +
                 " counts, want >= " + std::to_string(use_layers) + " x " + std::to_string(use_experts);
        return std::nullopt;
    }
    if (get<std::uint32_t>(b, 24) != 1) {
        reason = "count type " + std::to_string(get<std::uint32_t>(b, 24)) + ", want 1 (u64)";
        return std::nullopt;
    }
    const std::uint64_t want = header + std::uint64_t{8} * layers * experts;
    if (b.size() != want) {
        reason = std::to_string(b.size()) + " bytes, want " + std::to_string(want);
        return std::nullopt;
    }
    ProfileData d;
    d.k = get<std::uint32_t>(b, 28);
    d.tokens = get<std::uint64_t>(b, 32);
    d.source = text(b, 40, 56);
    d.model = text(b, 96, 32);
    d.layers = static_cast<std::uint16_t>(use_layers);
    d.experts = static_cast<std::uint16_t>(use_experts);
    const std::size_t cells = std::size_t{use_layers} * use_experts;
    d.counts.resize(cells);
    std::memcpy(d.counts.data(), b.data() + header, cells * 8);
    return d;
}

void warn(const std::string& what, const std::filesystem::path& path, const std::string& reason) {
    std::cerr << "amiom placement: warning: " << what << ": " << path.string() << ": " << reason << '\n';
}

// Writes all of `b` to `fd`.
bool write_all(int fd, const std::vector<std::uint8_t>& b) {
    std::size_t done = 0;
    while (done < b.size()) {
        const ssize_t n = ::write(fd, b.data() + done, b.size() - done);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

}  // namespace

UsageProfile UsageProfile::load(const ProfileOptions& options) {
    UsageProfile p;
    p.options_ = options;
    std::string reason;
    std::optional<ProfileData> shipped;
    if (options.shipped.empty()) {
        if (options.layers == 0 || options.experts == 0 || options.k == 0) {
            throw std::invalid_argument(
                "usage profile: the uniform profile needs layers, experts and k, got " +
                std::to_string(options.layers) + ", " + std::to_string(options.experts) + ", " +
                std::to_string(options.k));
        }
        shipped = ProfileData{
            .k = options.k,
            .layers = options.layers,
            .experts = options.experts,
            .counts = std::vector<std::uint64_t>(std::size_t{options.layers} * options.experts, 1)};
    } else {
        shipped = read_profile(options.shipped, options.layers, options.experts, reason);
    }
    if (!shipped) {
        throw std::runtime_error(
            "usage profile: " + options.shipped.string() + ": " + (reason.empty() ? "no such file" : reason));
    }
    p.k_ = shipped->k;
    p.model_ = shipped->model;
    p.layers_ = shipped->layers;
    p.experts_ = shipped->experts;
    p.combined_ = std::move(shipped->counts);
    p.learned_.assign(p.combined_.size(), 0);
    if (!options.shipped_only) {
        std::optional<ProfileData> learned = read_profile(options.learned, p.layers_, p.experts_, reason);
        if (learned) {
            p.learned_ = std::move(learned->counts);
            p.learned_tokens_ = learned->tokens;
            p.learned_has_shipped_ = learned->source == kLearnedWithShipped;
            if (p.learned_has_shipped_) {
                p.combined_ = p.learned_;
            } else {
                for (std::size_t i = 0; i < p.combined_.size(); ++i) {
                    p.combined_[i] += p.learned_[i];
                }
            }
        } else if (!reason.empty()) {
            warn("learned usage profile ignored", options.learned, reason);
        }
    }
    return p;
}

std::span<const std::uint64_t> UsageProfile::counts(std::uint16_t layer) const {
    if (layer >= layers_) {
        throw std::invalid_argument("usage profile: layer " + std::to_string(layer) + " out of range");
    }
    return std::span<const std::uint64_t>(combined_).subspan(std::size_t{layer} * experts_, experts_);
}

void UsageProfile::count(const LayerStep& step) {
    if (options_.shipped_only) {
        return;
    }
    if (step.layer >= layers_) {
        throw std::invalid_argument("usage profile: layer " + std::to_string(step.layer) + " out of range");
    }
    const std::size_t row = std::size_t{step.layer} * experts_;
    for (const Expert e : step.experts) {
        if (e < 0) {
            continue;
        }
        if (e >= experts_) {
            throw std::invalid_argument("usage profile: expert " + std::to_string(e) + " out of range");
        }
        ++learned_[row + static_cast<std::size_t>(e)];
        ++combined_[row + static_cast<std::size_t>(e)];
    }
    if (step.layer == 0) {
        learned_tokens_ += step.tokens;
    }
}

void UsageProfile::refresh_80_20(const UsageProfile& recent, float recent_weight) {
    if (!(recent_weight > 0.0f && recent_weight <= 1.0f)) {
        throw std::invalid_argument(
            "usage profile: refresh weight " + std::to_string(recent_weight) + " outside (0, 1]");
    }
    if (recent.layers_ != layers_ || recent.experts_ != experts_) {
        throw std::invalid_argument(
            "usage profile: refresh with " + std::to_string(recent.layers_) + " x " + std::to_string(recent.experts_) +
            " experts, the profile has " + std::to_string(layers_) + " x " + std::to_string(experts_));
    }
    // The weight in millionths, so 0.8f is 4/5 exactly and the prior is a quarter of the recent total.
    const long double num = std::round((1.0L - static_cast<long double>(recent_weight)) * 1e6L);
    const long double den = std::round(static_cast<long double>(recent_weight) * 1e6L);
    constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t l = 0; l < layers_; ++l) {
        const std::size_t row = l * experts_;
        unsigned __int128 rt = 0, ht = 0;
        for (std::size_t e = 0; e < experts_; ++e) {
            rt += recent.combined_[row + e];
            ht += combined_[row + e];
        }
        if (rt == 0) {
            continue;  // nothing recent: the historical counts stay
        }
        const long double prior = static_cast<long double>(rt) * num / den;  // the prior's total
        for (std::size_t e = 0; e < experts_; ++e) {
            unsigned __int128 v = recent.combined_[row + e];
            if (ht != 0) {
                const long double share =
                    static_cast<long double>(combined_[row + e]) * prior / static_cast<long double>(ht);
                const long double rounded = std::floor(share + 0.5L);
                v += rounded >= static_cast<long double>(kMax) ? kMax : static_cast<std::uint64_t>(rounded);
            }
            combined_[row + e] = v > kMax ? kMax : static_cast<std::uint64_t>(v);
        }
    }
    learned_ = combined_;
    learned_has_shipped_ = true;
}

bool UsageProfile::save() const {
    if (options_.read_only || options_.shipped_only) {
        return true;
    }
    const std::size_t cells = learned_.size();
    std::vector<std::uint8_t> b(kHeaderBytes + cells * 8, 0);
    std::memcpy(b.data(), "TTIOM-UP", 8);
    put<std::uint16_t>(b, 8, 1);
    put<std::uint16_t>(b, 10, 0);
    put<std::uint32_t>(b, 12, kHeaderBytes);
    put<std::uint32_t>(b, 16, layers_);
    put<std::uint32_t>(b, 20, experts_);
    put<std::uint32_t>(b, 24, 1);
    put<std::uint32_t>(b, 28, k_);
    put<std::uint64_t>(b, 32, learned_tokens_);
    const std::string source = learned_has_shipped_ ? kLearnedWithShipped : "learned";
    std::memcpy(b.data() + 40, source.data(), source.size());
    const std::string model = model_.empty() ? kModel : model_;
    std::memcpy(b.data() + 96, model.data(), std::min<std::size_t>(model.size(), 32));
    std::memcpy(b.data() + kHeaderBytes, learned_.data(), cells * 8);

    const std::filesystem::path& path = options_.learned;
    if (!path.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            warn("cannot save the learned usage profile", path, ec.message());
            return false;
        }
    }
    const std::string tmp = path.string() + ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        warn("cannot save the learned usage profile", path, std::strerror(errno));
        return false;
    }
    const bool written = write_all(fd, b) && ::fsync(fd) == 0;
    const int write_errno = errno;
    const bool closed = ::close(fd) == 0;
    if (!written || !closed || std::rename(tmp.c_str(), path.c_str()) != 0) {
        warn("cannot save the learned usage profile", path, std::strerror(written ? errno : write_errno));
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        return false;
    }
    return true;
}

}  // namespace amiom::placement
