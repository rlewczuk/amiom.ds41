// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/fp8_repack.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/loader/ue8m0.hpp"

namespace amiom::model::detail {

namespace {

constexpr std::size_t kTile = 32;
constexpr std::size_t kParallelThresholdElems = std::size_t{1024} * std::size_t{1024};
constexpr std::size_t kMaxRepackThreads = 12;

const std::array<float, 256>& e4m3_lut() noexcept {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> t{};
        for (unsigned c = 0; c < 256; ++c) {
            if ((c & 0x7Fu) == 0x7Fu) {
                t[c] = std::numeric_limits<float>::quiet_NaN();
                continue;
            }
            const unsigned exp = (c >> 3) & 0x0Fu;
            const unsigned mant = c & 0x07u;
            const float mag = (exp == 0u)
                                  ? std::ldexp(static_cast<float>(mant), -9)
                                  : std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
            t[c] = ((c & 0x80u) != 0u) ? -mag : mag;
        }
        return t;
    }();
    return lut;
}

const std::array<float, 256>& ue8m0_lut() noexcept {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> t{};
        for (int s = 0; s < 256; ++s) {
            if (s == 255) {
                t[static_cast<std::size_t>(s)] = std::numeric_limits<float>::quiet_NaN();
            } else {
                t[static_cast<std::size_t>(s)] = std::ldexp(1.0f, s - 127);
            }
        }
        return t;
    }();
    return lut;
}

[[nodiscard]] bool bf16_equal_signed_zero(std::uint16_t a, std::uint16_t b) noexcept {
    if (a == b) {
        return true;
    }
    return ((a | b) & 0x7FFFu) == 0u;
}

[[nodiscard]] bool repack_one_tile(
    std::span<const std::uint16_t> src,
    std::size_t n,
    std::size_t k,
    std::size_t rb,
    std::size_t cb,
    std::size_t scale_cols,
    std::vector<std::uint8_t>& codes,
    std::vector<std::uint8_t>& scales) noexcept {
    const std::size_t r_begin = rb * kTile;
    const std::size_t r_end = std::min(r_begin + kTile, n);
    const std::size_t c_begin = cb * kTile;

    std::uint16_t max_abs_bits = 0;
    for (std::size_t r = r_begin; r < r_end; ++r) {
        const std::uint16_t* row = src.data() + r * k + c_begin;
        for (std::size_t j = 0; j < kTile; ++j) {
            const std::uint16_t abs_bits = static_cast<std::uint16_t>(row[j] & 0x7FFFu);
            if (abs_bits >= 0x7F80u) {
                return false;  // NaN or Inf
            }
            if (abs_bits > max_abs_bits) {
                max_abs_bits = abs_bits;
            }
        }
    }

    if (max_abs_bits == 0u) {
        scales[rb * scale_cols + cb] = 127u;
        for (std::size_t r = r_begin; r < r_end; ++r) {
            std::uint8_t* dst = codes.data() + r * k + c_begin;
            for (std::size_t j = 0; j < kTile; ++j) {
                dst[j] = 0u;
            }
        }
        return true;
    }

    const float amax = BFloat16{max_abs_bits}.to_float();
    int exp = 0;
    const float frac = std::frexp(amax, &exp);
    const int p = (frac <= 0.875f) ? (exp - 9) : (exp - 8);
    const int s_int = std::max(0, 127 + p);
    if (s_int > static_cast<int>(kMaxSafeUe8m0)) {
        return false;
    }

    const auto s = static_cast<std::uint8_t>(s_int);
    scales[rb * scale_cols + cb] = s;
    const float scale = ue8m0_lut()[s];
    const float inv_scale = std::ldexp(1.0f, 127 - s_int);
    const auto& e4m3 = e4m3_lut();

    for (std::size_t r = r_begin; r < r_end; ++r) {
        const std::uint16_t* row = src.data() + r * k + c_begin;
        std::uint8_t* dst = codes.data() + r * k + c_begin;
        for (std::size_t j = 0; j < kTile; ++j) {
            const std::uint16_t bits = row[j];
            if ((bits & 0x7FFFu) == 0u) {
                dst[j] = static_cast<std::uint8_t>((bits >> 8) & 0x80u);
                continue;
            }
            const float val = BFloat16{bits}.to_float();
            const float q = val * inv_scale;
            const std::uint32_t u = std::bit_cast<std::uint32_t>(q);
            const std::uint8_t sign = static_cast<std::uint8_t>((u >> 24) & 0x80u);
            const std::uint32_t abs_u = u & 0x7FFFFFFFu;

            std::uint8_t code = 0;
            if (abs_u >= 0x3C800000u) {
                // Normal OCP E4M3FN range [2^-6, 448]. Lower 20 F32 mantissa bits must be zero for exactness.
                if ((abs_u & 0x000FFFFFu) != 0u) {
                    return false;
                }
                const std::uint32_t f32_exp = abs_u >> 23;
                if (f32_exp < 121u || f32_exp > 135u) {
                    return false;
                }
                const std::uint32_t e4_exp = f32_exp - 120u;
                const std::uint32_t e4_mant = (abs_u >> 20) & 0x07u;
                if (e4_exp == 15u && e4_mant == 7u) {
                    return false;
                }
                code = static_cast<std::uint8_t>(sign | (e4_exp << 3) | e4_mant);
            } else {
                const float sub = std::fabs(q) * 512.0f;
                const long rounded = std::lround(sub);
                if (rounded < 0 || rounded > 7) {
                    return false;
                }
                const auto m = static_cast<std::uint32_t>(rounded);
                code = static_cast<std::uint8_t>(sign | m);
            }

            const std::uint16_t recon_bf16 = BFloat16::from_float_rne(e4m3[code] * scale).bits;
            if (!bf16_equal_signed_zero(recon_bf16, bits)) {
                return false;
            }
            dst[j] = code;
        }
    }
    return true;
}

}  // namespace

Fp8RepackResult repack_bf16_to_fp8(
    std::span<const std::uint16_t> src_bf16, std::size_t n, std::size_t k, std::size_t max_threads) {
    if (n != 0u && k > std::numeric_limits<std::size_t>::max() / n) {
        throw std::invalid_argument("repack_bf16_to_fp8: N * K overflows size_t");
    }
    if (src_bf16.size() != n * k) {
        throw std::invalid_argument(
            "repack_bf16_to_fp8: input span size " + std::to_string(src_bf16.size()) +
            " does not match N*K=" + std::to_string(n * k));
    }
    if (n == 0u || k == 0u || (k % kTile) != 0u) {
        return {};
    }

    const std::size_t scale_rows = (n + kTile - 1u) / kTile;
    const std::size_t scale_cols = k / kTile;

    Fp8RepackResult out;
    out.n = n;
    out.k = k;
    out.scale_rows = scale_rows;
    out.scale_cols = scale_cols;
    out.codes.resize(n * k);
    out.scales.resize(scale_rows * scale_cols);

    // Ensure static lookup tables are initialized before spawning any worker threads.
    (void)e4m3_lut();
    (void)ue8m0_lut();

    const std::size_t hw_threads = std::max<std::size_t>(1u, std::thread::hardware_concurrency());
    const std::size_t requested = (max_threads == 0u) ? hw_threads : max_threads;
    const std::size_t n_threads = (n * k >= kParallelThresholdElems && scale_rows >= 4u)
                                      ? std::min({requested, kMaxRepackThreads, scale_rows})
                                      : 1u;

    std::atomic<bool> ok{true};
    auto process_strip = [&](std::size_t rb_begin, std::size_t rb_end) {
        for (std::size_t rb = rb_begin; rb < rb_end; ++rb) {
            if (!ok.load(std::memory_order_relaxed)) {
                return;
            }
            for (std::size_t cb = 0; cb < scale_cols; ++cb) {
                if (!repack_one_tile(src_bf16, n, k, rb, cb, scale_cols, out.codes, out.scales)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }
    };

    if (n_threads <= 1u) {
        process_strip(0, scale_rows);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(n_threads - 1u);
        const std::size_t base = scale_rows / n_threads;
        const std::size_t rem = scale_rows % n_threads;
        std::size_t cursor = 0;
        for (std::size_t t = 0; t < n_threads; ++t) {
            const std::size_t count = base + (t < rem ? 1u : 0u);
            const std::size_t begin = cursor;
            const std::size_t end = cursor + count;
            cursor = end;
            if (t + 1u < n_threads) {
                workers.emplace_back(process_strip, begin, end);
            } else {
                process_strip(begin, end);
            }
        }
        for (auto& w : workers) {
            w.join();
        }
    }

    if (!ok.load(std::memory_order_relaxed)) {
        return {};
    }
    out.exact = true;
    return out;
}

}  // namespace amiom::model::detail
