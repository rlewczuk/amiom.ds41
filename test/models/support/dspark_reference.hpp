// SPDX-License-Identifier: Apache-2.0

// Pure CPU/F32 reference DSpark draft forward for device_dspark_forward parity tests.
// Mirrors the GPU op dtypes/rounding: BF16 op outputs, Fp8E8m0(32) activation rounding,
// Fp8E8m0(32) + MXFP4 routed-expert quantization, lagged F32 mHC, F32 Markov/confidence.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/model/backbone.hpp"
#include "amiom/model/dspark_ring.hpp"
#include "amiom/model/dspark_weights.hpp"
#include "amiom/model/weights.hpp"
#include "amiom/shape.hpp"
#include "amiom/tensor.hpp"

namespace amiom::test::models {

using amiom::model::BackboneWeights;
using amiom::model::DenseMatrixWeight;
using amiom::model::DsparkConfig;
using amiom::model::DsparkRingPool;
using amiom::model::DsparkSessionCursor;
using amiom::model::DsparkWeights;
using amiom::model::TokenEmbedding;

struct RefDsparkStage {
    std::vector<float> attn_norm, q_norm, kv_norm, attn_sink, ffn_norm;
    std::vector<float> hc_attn_fn, hc_attn_base, hc_attn_scale;
    std::vector<float> hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    std::vector<float> gate_w, gate_b;
    std::vector<float> wq_a, wq_b, wkv, wo_a, wo_b;
    std::vector<float> shared_w1, shared_w3, shared_w2;
    std::vector<float> w1, w3, w2;  // dequantized MXFP4 [E, ...]
};

struct RefDsparkWeights {
    int dim = 0;
    int head_dim = 0;
    int q_lora = 0;
    int markov_rank = 0;
    int vocab = 0;
    int n_heads = 0;
    int o_groups = 0;
    int o_lora = 0;
    int moe_inter = 0;
    int expert_count = 0;
    int top_k = 0;
    int window = 0;
    int block = 5;
    float route_scale = 1.5f;
    float norm_eps = 1e-20f;
    std::vector<float> output_norm;
    std::vector<float> conf_proj;
    std::vector<float> markov_w1;      // [vocab, markov_rank]
    std::vector<float> markov_w2;      // [vocab, markov_rank]
    std::vector<float> output_weight;  // [vocab, dim] BF16-rounded values
    std::array<RefDsparkStage, 3> stages;
};

struct RefRingContext {
    std::array<std::vector<float>, 3> kv;  // each [128, 512] BF16-rounded values
};

struct RefDsparkResult {
    std::array<std::vector<float>, 3> stage_out;  // each [5, 4, dim] (streams after stage FFN)
    std::vector<float> h_pre_norm_step;           // [5, dim] step-major
    std::vector<float> base_logits;               // [5, vocab] F32 (BF16 logits widened)
    std::vector<float> markov_logits;             // [5, vocab] F32
    std::array<std::int32_t, 5> tokens{};
    std::array<float, 5> conf_logits{};
    std::array<float, 5> top2_margins{};
};

namespace ref_dspark_detail {

inline float bf16(float v) { return BFloat16::from_float_rne(v).to_float(); }
inline float bf16_from_bits(std::uint16_t bits) { return BFloat16{bits}.to_float(); }

inline void bf16_round(std::vector<float>& v) {
    for (float& x : v) {
        x = bf16(x);
    }
}

inline std::vector<float> read_f32_or_bf16(const Tensor& t) {
    if (t.dtype() == DataType::F32) {
        return t.to_vector<float>();
    }
    if (t.dtype() == DataType::BF16) {
        const auto bits = t.to_vector<std::uint16_t>();
        std::vector<float> out(bits.size());
        for (std::size_t i = 0u; i < bits.size(); ++i) {
            out[i] = bf16_from_bits(bits[i]);
        }
        return out;
    }
    throw std::invalid_argument("ref_dspark: unsupported tensor dtype " + std::string(dtype_name(t.dtype())));
}

inline std::vector<float> read_dense(const DenseMatrixWeight& w) {
    if (w.kind != DenseMatrixWeight::Kind::Bf16) {
        throw std::invalid_argument("ref_dspark: dense weight must be BF16 kind");
    }
    return read_f32_or_bf16(w.raw);
}

inline float e2m1_from_code(std::uint8_t c) noexcept {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kMag[c & 7u];
    return (c & 8u) != 0u ? -mag : mag;
}

inline std::vector<float> read_mxfp4(const Tensor& t) {
    const auto bytes = t.to_vector<std::uint8_t>();
    const std::size_t blocks = bytes.size() / 17u;
    if (blocks * 17u != bytes.size()) {
        throw std::invalid_argument("ref_dspark: MXFP4 payload not a multiple of 17 B blocks");
    }
    std::vector<float> out(blocks * 32u);
    for (std::size_t b = 0u; b < blocks; ++b) {
        const std::uint8_t* p = bytes.data() + b * 17u;
        const std::uint8_t s = p[0];
        const float scale = (s == 0u) ? 0.0f : std::ldexp(1.0f, static_cast<int>(s) - 127);
        float* dst = out.data() + b * 32u;
        for (std::size_t i = 0u; i < 16u; ++i) {
            dst[i] = e2m1_from_code(static_cast<std::uint8_t>(p[1u + i] & 0x0Fu)) * scale;
            dst[16u + i] = e2m1_from_code(static_cast<std::uint8_t>(p[1u + i] >> 4u)) * scale;
        }
    }
    return out;
}

inline std::uint8_t f32_to_e4m3_rne_satfinite(float q) noexcept {
    std::uint32_t u = 0u;
    std::memcpy(&u, &q, sizeof(u));
    const std::uint8_t sign = static_cast<std::uint8_t>((u >> 24) & 0x80u);
    const std::uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x43E00000u) {
        return static_cast<std::uint8_t>(sign | 0x7Eu);
    }
    const std::uint32_t f32_exp = abs_u >> 23;
    if (f32_exp >= 121u) {
        const std::uint32_t f32_mant = abs_u & 0x007FFFFFu;
        const std::uint32_t m = f32_mant >> 20u;
        const std::uint32_t rem = f32_mant & 0x000FFFFFu;
        std::uint32_t code = ((f32_exp - 120u) << 3u) | m;
        if (rem > 0x00080000u || (rem == 0x00080000u && (m & 1u) != 0u)) {
            ++code;
        }
        return static_cast<std::uint8_t>(sign | code);
    }
    if (f32_exp < 117u) {
        return sign;
    }
    const std::uint32_t sig = 0x00800000u | (abs_u & 0x007FFFFFu);
    const std::uint32_t shift = 141u - f32_exp;
    std::uint32_t q_sub = sig >> shift;
    const std::uint32_t half = 1u << (shift - 1u);
    const std::uint32_t rem = sig & ((1u << shift) - 1u);
    if (rem > half || (rem == half && (q_sub & 1u) != 0u)) {
        ++q_sub;
    }
    return static_cast<std::uint8_t>(sign | q_sub);
}

inline float e4m3_to_f32(std::uint8_t code) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(code & 0x80u) << 24u;
    const std::uint32_t exp = (code >> 3u) & 0x0Fu;
    const std::uint32_t mant = code & 0x07u;
    std::uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            const float mag = static_cast<float>(mant) * std::ldexp(1.0f, -9);
            std::memcpy(&bits, &mag, sizeof(bits));
            bits |= sign;
        }
    } else {
        bits = sign | ((exp + 120u) << 23u) | (mant << 20u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Block quantize a row [cols] of BF16-rounded values to FP8 E8M0(32); returns dequantized BF16 values
// matching ops::round_activations.
inline void round_fp8_e8m0_32_inplace(std::vector<float>& row) {
    constexpr float kInv448 = static_cast<float>(1.0 / 448.0);
    const std::size_t cols = row.size();
    for (std::size_t base = 0u; base < cols; base += 32u) {
        float amax = 0.0f;
        for (std::size_t i = 0u; i < 32u; ++i) {
            amax = std::max(amax, std::fabs(row[base + i]));
        }
        const float p = std::max(amax, 1e-4f) * kInv448;
        std::uint32_t pu = 0u;
        std::memcpy(&pu, &p, sizeof(pu));
        const std::uint32_t biased_k = ((pu >> 23u) & 0xFFu) + (((pu & 0x007FFFFFu) != 0u) ? 1u : 0u);
        const std::uint32_t inv_s_bits = (254u - biased_k) << 23u;
        float inv_s = 0.0f;
        std::memcpy(&inv_s, &inv_s_bits, sizeof(inv_s));
        const std::uint32_t scale_bits = biased_k << 23u;
        float scale = 0.0f;
        std::memcpy(&scale, &scale_bits, sizeof(scale));
        for (std::size_t i = 0u; i < 32u; ++i) {
            const std::uint8_t code = f32_to_e4m3_rne_satfinite(row[base + i] * inv_s);
            row[base + i] = bf16(e4m3_to_f32(code) * scale);
        }
    }
}

// MoE activation quantization (no BF16 output rounding): returns dequantized FP8 E8M0(32) values.
inline std::vector<float> quantize_fp8_e8m0_32(const std::vector<float>& row) {
    constexpr float kInv448 = static_cast<float>(1.0 / 448.0);
    std::vector<float> out(row.size());
    for (std::size_t base = 0u; base < row.size(); base += 32u) {
        float amax = 0.0f;
        for (std::size_t i = 0u; i < 32u; ++i) {
            amax = std::max(amax, std::fabs(row[base + i]));
        }
        const float p = std::max(amax, 1e-4f) * kInv448;
        std::uint32_t pu = 0u;
        std::memcpy(&pu, &p, sizeof(pu));
        const std::uint32_t biased_k = ((pu >> 23u) & 0xFFu) + (((pu & 0x007FFFFFu) != 0u) ? 1u : 0u);
        const std::uint32_t inv_s_bits = (254u - biased_k) << 23u;
        float inv_s = 0.0f;
        std::memcpy(&inv_s, &inv_s_bits, sizeof(inv_s));
        const std::uint32_t scale_bits = biased_k << 23u;
        float scale = 0.0f;
        std::memcpy(&scale, &scale_bits, sizeof(scale));
        for (std::size_t i = 0u; i < 32u; ++i) {
            const std::uint8_t code = f32_to_e4m3_rne_satfinite(row[base + i] * inv_s);
            out[base + i] = e4m3_to_f32(code) * scale;
        }
    }
    return out;
}

inline std::vector<float> rmsnorm_f32_input(
    const float* x, std::size_t cols, const std::vector<float>& weight, float eps) {
    double sq = 0.0;
    for (std::size_t i = 0u; i < cols; ++i) {
        sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(cols) + eps));
    std::vector<float> out(cols);
    for (std::size_t i = 0u; i < cols; ++i) {
        out[i] = x[i] * inv * weight[i];
    }
    return out;
}

inline std::vector<float> rmsnorm_bf16_rows(
    const std::vector<float>& x, std::size_t rows, std::size_t cols, const std::vector<float>& weight, float eps) {
    std::vector<float> out(rows * cols);
    for (std::size_t r = 0u; r < rows; ++r) {
        std::vector<float> row = rmsnorm_f32_input(x.data() + r * cols, cols, weight, eps);
        for (std::size_t c = 0u; c < cols; ++c) {
            out[r * cols + c] = bf16(row[c]);
        }
    }
    return out;
}

inline std::vector<float> linear_bf16(
    const std::vector<float>& a, std::size_t m, std::size_t k, const std::vector<float>& w, std::size_t n) {
    std::vector<float> out(m * n);
    for (std::size_t r = 0u; r < m; ++r) {
        for (std::size_t c = 0u; c < n; ++c) {
            double acc = 0.0;
            const float* ar = a.data() + r * k;
            const float* wr = w.data() + c * k;
            for (std::size_t t = 0u; t < k; ++t) {
                acc += static_cast<double>(ar[t]) * static_cast<double>(wr[t]);
            }
            out[r * n + c] = bf16(static_cast<float>(acc));
        }
    }
    return out;
}

inline double dot_f32(const float* a, const float* b, std::size_t n) {
    double acc = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return acc;
}

inline void ref_rope_apply(
    std::vector<float>& x,
    std::size_t rows,
    std::size_t heads,
    std::size_t head_dim,
    std::size_t rope_dim,
    std::int64_t pos,
    bool inverse) {
    const std::size_t half = rope_dim / 2u;
    const std::size_t prefix = head_dim - rope_dim;
    std::vector<double> cosv(half), sinv(half);
    for (std::size_t i = 0u; i < half; ++i) {
        const double freq = 1.0 / std::pow(10000.0, static_cast<double>(2u * i) / static_cast<double>(rope_dim));
        const double angle = static_cast<double>(pos) * freq;
        cosv[i] = std::cos(angle);
        sinv[i] = std::sin(angle);
    }
    for (std::size_t r = 0u; r < rows; ++r) {
        for (std::size_t h = 0u; h < heads; ++h) {
            float* head = x.data() + (r * heads + h) * head_dim + prefix;
            for (std::size_t i = 0u; i < half; ++i) {
                const float a = head[2u * i];
                const float b = head[2u * i + 1u];
                const float c = static_cast<float>(cosv[i]);
                const float s = static_cast<float>(sinv[i]);
                const float y0 = inverse ? (a * c + b * s) : (a * c - b * s);
                const float y1 = inverse ? (-a * s + b * c) : (a * s + b * c);
                head[2u * i] = bf16(y0);
                head[2u * i + 1u] = bf16(y1);
            }
        }
    }
}

inline std::vector<float> hc_pre(
    const std::vector<float>& streams, const std::vector<float>& pre, std::size_t rows, std::size_t dim) {
    std::vector<float> out(rows * dim);
    for (std::size_t r = 0u; r < rows; ++r) {
        const float* p = pre.data() + r * 4u;
        for (std::size_t d = 0u; d < dim; ++d) {
            const float v0 = streams[(r * 4u + 0u) * dim + d];
            const float v1 = streams[(r * 4u + 1u) * dim + d];
            const float v2 = streams[(r * 4u + 2u) * dim + d];
            const float v3 = streams[(r * 4u + 3u) * dim + d];
            out[r * dim + d] = p[3] * v3 + (p[2] * v2 + (p[1] * v1 + p[0] * v0));
        }
    }
    return out;
}

inline std::vector<float> hc_post(
    const std::vector<float>& x,
    const std::vector<float>& residual,
    const std::vector<float>& post,
    const std::vector<float>& comb,
    std::size_t rows,
    std::size_t dim) {
    std::vector<float> out(rows * 4u * dim);
    for (std::size_t r = 0u; r < rows; ++r) {
        const float* pv = post.data() + r * 4u;
        const float* cv = comb.data() + r * 16u;
        for (std::size_t j = 0u; j < 4u; ++j) {
            for (std::size_t d = 0u; d < dim; ++d) {
                const float v0 = residual[(r * 4u + 0u) * dim + d];
                const float v1 = residual[(r * 4u + 1u) * dim + d];
                const float v2 = residual[(r * 4u + 2u) * dim + d];
                const float v3 = residual[(r * 4u + 3u) * dim + d];
                const float res_mix = cv[std::size_t{3} * 4u + j] * v3 +
                                      (cv[std::size_t{2} * 4u + j] * v2 +
                                       (cv[std::size_t{1} * 4u + j] * v1 + cv[std::size_t{0} * 4u + j] * v0));
                out[(r * 4u + j) * dim + d] = pv[j] * x[r * dim + d] + res_mix;
            }
        }
    }
    return out;
}

inline std::vector<float> hc_mixes(
    const std::vector<float>& streams, const std::vector<float>& fn, std::size_t rows, std::size_t dim, float eps) {
    const std::size_t flat = 4u * dim;
    std::vector<float> out(rows * 24u);
    for (std::size_t r = 0u; r < rows; ++r) {
        const float* x = streams.data() + r * flat;
        double sq = 0.0;
        for (std::size_t t = 0u; t < flat; ++t) {
            sq += static_cast<double>(x[t]) * static_cast<double>(x[t]);
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(flat) + eps));
        for (std::size_t c = 0u; c < 24u; ++c) {
            const float* f = fn.data() + c * flat;
            out[r * 24u + c] = static_cast<float>(dot_f32(x, f, flat)) * inv;
        }
    }
    return out;
}

inline void hc_split(
    const std::vector<float>& mixes,
    const std::vector<float>& scale,
    const std::vector<float>& base,
    std::size_t rows,
    float eps,
    int iters,
    std::vector<float>& pre,
    std::vector<float>& post,
    std::vector<float>& comb) {
    pre.assign(rows * 4u, 0.0f);
    post.assign(rows * 4u, 0.0f);
    comb.assign(rows * 16u, 0.0f);
    auto sigm = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
    for (std::size_t r = 0u; r < rows; ++r) {
        const float* m = mixes.data() + r * 24u;
        for (std::size_t e = 0u; e < 4u; ++e) {
            pre[r * 4u + e] = sigm(m[e] * scale[0] + base[e]) + eps;
            post[r * 4u + e] = 2.0f * sigm(m[4u + e] * scale[1] + base[4u + e]);
        }
        float x[4][4];
        for (std::size_t e = 0u; e < 16u; ++e) {
            x[e / 4u][e % 4u] = m[8u + e] * scale[2] + base[8u + e];
        }
        // Initial row softmax + eps, then column normalization + eps.
        for (std::size_t row = 0u; row < 4u; ++row) {
            float mx = x[row][0];
            for (std::size_t c = 1u; c < 4u; ++c) {
                mx = std::max(mx, x[row][c]);
            }
            float sum = 0.0f;
            for (std::size_t c = 0u; c < 4u; ++c) {
                x[row][c] = std::exp(x[row][c] - mx);
                sum += x[row][c];
            }
            for (std::size_t c = 0u; c < 4u; ++c) {
                x[row][c] = x[row][c] / sum + eps;
            }
        }
        auto col_norm = [&]() {
            for (std::size_t c = 0u; c < 4u; ++c) {
                float cs = x[0][c] + x[1][c] + x[2][c] + x[3][c];
                for (std::size_t row = 0u; row < 4u; ++row) {
                    x[row][c] = x[row][c] / (cs + eps);
                }
            }
        };
        auto row_norm = [&]() {
            for (std::size_t row = 0u; row < 4u; ++row) {
                float rs = x[row][0] + x[row][1] + x[row][2] + x[row][3];
                for (std::size_t c = 0u; c < 4u; ++c) {
                    x[row][c] = x[row][c] / (rs + eps);
                }
            }
        };
        col_norm();
        for (int it = 1; it < iters; ++it) {
            row_norm();
            col_norm();
        }
        for (std::size_t row = 0u; row < 4u; ++row) {
            for (std::size_t c = 0u; c < 4u; ++c) {
                comb[r * 16u + row * 4u + c] = x[row][c];
            }
        }
    }
}

inline float sqrt_softplus(float z) {
    if (std::isnan(z)) {
        return z;
    }
    if (z > 20.0f) {
        return std::sqrt(z);
    }
    const float e = std::exp(z);
    const float sp = (z < -10.0f) ? (e - 0.5f * e * e) : std::log1p(e);
    return std::sqrt(sp);
}

inline float silu_glu_f32(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = std::min(g, limit);
        u = std::min(std::max(u, -limit), limit);
    }
    const float silu_g = (g < -88.0f) ? 0.0f : (g / (1.0f + std::exp(-g)));
    return silu_g * u;
}

inline float softmax_sink_inv(float m, float l_sum, float sink) {
    constexpr float kLog2E = 1.4426950408889634f;
    const float sink_l2 = sink * kLog2E;
    const float m_eff = std::max(m, sink_l2);
    const float num_scale = std::exp2(m - m_eff);
    const float sink_exp = std::exp2(sink_l2 - m_eff);
    const float denom = l_sum * num_scale + sink_exp;
    return (denom > 0.0f) ? (num_scale / denom) : 0.0f;
}

}  // namespace ref_dspark_detail

inline RefDsparkWeights load_ref_dspark_weights(
    const amiom::model::DsparkWeights& dw, const amiom::model::BackboneWeights& bw) {
    using namespace ref_dspark_detail;
    if (dw.world_size != 1 || dw.ranks.empty()) {
        throw std::invalid_argument("load_ref_dspark_weights: world_size must be 1");
    }
    const auto& cfg = dw.config;
    const auto& rw = dw.ranks[0];
    RefDsparkWeights out;
    out.dim = cfg.dim;
    out.head_dim = cfg.head_dim;
    out.q_lora = cfg.q_lora_rank;
    out.markov_rank = cfg.markov_rank;
    out.vocab = cfg.vocab_size;
    out.n_heads = cfg.n_heads;
    out.o_groups = cfg.o_groups;
    out.o_lora = cfg.o_lora_rank;
    out.moe_inter = cfg.moe_inter_dim;
    out.expert_count = cfg.expert_count;
    out.top_k = cfg.expert_used_count;
    out.window = cfg.window_size;
    out.block = cfg.block_size;
    out.route_scale = cfg.route_scale;
    out.norm_eps = cfg.rms_norm_eps;
    out.output_norm = read_f32_or_bf16(rw.output_norm);
    out.conf_proj = read_f32_or_bf16(rw.conf_proj);
    out.markov_w1 = read_f32_or_bf16(rw.markov_w1);
    out.markov_w2 = read_dense(rw.markov_w2_shard);
    out.output_weight = read_dense(bw.ranks[0].output_weight);

    for (std::size_t s = 0u; s < 3u; ++s) {
        const auto& sw = rw.stages[s];
        auto& rs = out.stages[s];
        rs.attn_norm = read_f32_or_bf16(sw.attn_norm);
        rs.q_norm = read_f32_or_bf16(sw.q_norm);
        rs.kv_norm = read_f32_or_bf16(sw.kv_norm);
        rs.attn_sink = read_f32_or_bf16(sw.attn_sink);
        rs.ffn_norm = read_f32_or_bf16(sw.ffn_norm);
        rs.hc_attn_fn = read_f32_or_bf16(sw.hc_attn_fn);
        rs.hc_attn_base = read_f32_or_bf16(sw.hc_attn_base);
        rs.hc_attn_scale = read_f32_or_bf16(sw.hc_attn_scale);
        rs.hc_ffn_fn = read_f32_or_bf16(sw.hc_ffn_fn);
        rs.hc_ffn_base = read_f32_or_bf16(sw.hc_ffn_base);
        rs.hc_ffn_scale = read_f32_or_bf16(sw.hc_ffn_scale);
        rs.gate_w = read_f32_or_bf16(sw.ffn_gate_weight);
        rs.gate_b = read_f32_or_bf16(sw.ffn_gate_bias);
        rs.wq_a = read_dense(sw.wq_a);
        rs.wq_b = read_dense(sw.wq_b);
        rs.wkv = read_dense(sw.wkv);
        rs.wo_a = read_dense(sw.wo_a);
        rs.wo_b = read_dense(sw.wo_b);
        rs.shared_w1 = read_dense(sw.shared_w1);
        rs.shared_w3 = read_dense(sw.shared_w3);
        rs.shared_w2 = read_dense(sw.shared_w2);
        const auto& pool = dw.experts.pools[0][s];
        rs.w1 = read_mxfp4(pool.w1);
        rs.w3 = read_mxfp4(pool.w3);
        rs.w2 = read_mxfp4(pool.w2);
    }
    return out;
}

inline RefRingContext read_ref_ring_context(const amiom::model::DsparkRingPool& rings, int session) {
    using namespace ref_dspark_detail;
    RefRingContext ctx;
    const auto& dcfg = rings.config();
    const std::size_t hd = 512u;
    for (int s = 0; s < 3; ++s) {
        const auto view = rings.session_ring_view(0, s, session);
        if (view.dtype() != DataType::BF16 || view.shape()[0] < static_cast<std::size_t>(dcfg.window_size)) {
            throw std::invalid_argument("read_ref_ring_context: expected Bf16Debug ring view");
        }
        const auto first = view.view(0u, Shape{static_cast<std::size_t>(dcfg.window_size), hd}, DataType::BF16);
        const auto bits = first.to_vector<std::uint16_t>();
        ctx.kv[static_cast<std::size_t>(s)].resize(bits.size());
        for (std::size_t i = 0u; i < bits.size(); ++i) {
            ctx.kv[static_cast<std::size_t>(s)][i] = bf16_from_bits(bits[i]);
        }
    }
    return ctx;
}

inline RefDsparkResult run_ref_dspark_session(
    const RefDsparkWeights& w,
    const RefRingContext& ring,
    const amiom::model::TokenEmbedding& embed,
    const amiom::model::DsparkSessionCursor& cursor,
    std::int32_t anchor_token,
    std::int64_t anchor_pos) {
    using namespace ref_dspark_detail;
    const std::size_t rows = static_cast<std::size_t>(w.block);
    const std::size_t dim = static_cast<std::size_t>(w.dim);
    const std::size_t hd = static_cast<std::size_t>(w.head_dim);
    const std::size_t heads = static_cast<std::size_t>(w.n_heads);
    const std::size_t q_lora = static_cast<std::size_t>(w.q_lora);
    const std::size_t og = static_cast<std::size_t>(w.o_groups);
    const std::size_t ol = static_cast<std::size_t>(w.o_lora);
    const std::size_t inter = static_cast<std::size_t>(w.moe_inter);
    const std::size_t experts = static_cast<std::size_t>(w.expert_count);
    const std::size_t vocab = static_cast<std::size_t>(w.vocab);
    const std::size_t mr = static_cast<std::size_t>(w.markov_rank);
    const std::size_t group_in = (heads * hd) / og;
    const float eps = w.norm_eps;

    RefDsparkResult res;
    for (auto& so : res.stage_out) {
        so.assign(rows * 4u * dim, 0.0f);
    }
    res.h_pre_norm_step.assign(rows * dim, 0.0f);
    res.base_logits.assign(rows * vocab, 0.0f);
    res.markov_logits.assign(rows * vocab, 0.0f);

    // 1. Embed [anchor, noise x 4].
    std::vector<std::int32_t> ids(rows, 1);
    ids[0] = anchor_token;
    std::vector<std::uint16_t> embed_bits(rows * dim);
    embed.gather_bf16(ids, embed_bits);
    std::vector<float> streams(rows * 4u * dim);
    for (std::size_t r = 0u; r < rows; ++r) {
        for (std::size_t d = 0u; d < dim; ++d) {
            const float v = bf16_from_bits(embed_bits[r * dim + d]);
            for (std::size_t s = 0u; s < 4u; ++s) {
                streams[(r * 4u + s) * dim + d] = v;
            }
        }
    }
    std::vector<float> pre(rows * 4u, 0.0f);
    for (std::size_t r = 0u; r < rows; ++r) {
        pre[r * 4u] = 1.0f;
    }

    // topk row (same slot map as device).
    std::vector<std::int32_t> topk(static_cast<std::size_t>(w.window + w.block), -1);
    amiom::model::build_dspark_draft_topk_idxs(
        cursor, w.window, w.block, std::span<std::int32_t>{topk.data(), topk.size()});

    // Cos/sin not needed explicitly: rope helper computes anchor_pos + row.
    std::vector<float> attn_x(rows * dim, 0.0f);

    for (std::size_t s = 0u; s < 3u; ++s) {
        const auto& sw = w.stages[s];
        std::vector<float> streams_in = streams;

        // Stage entry norm (stage 0) or previously prepared attn_x (stages 1/2).
        if (s == 0u) {
            std::vector<float> hpre = hc_pre(streams_in, pre, rows, dim);
            attn_x = rmsnorm_bf16_rows(hpre, rows, dim, sw.attn_norm, eps);
        }

        // Attention mHC mixes.
        std::vector<float> mixes = hc_mixes(streams_in, sw.hc_attn_fn, rows, dim, eps);
        std::vector<float> attn_pre, attn_post, attn_comb;
        hc_split(mixes, sw.hc_attn_scale, sw.hc_attn_base, rows, 1e-6f, 20, attn_pre, attn_post, attn_comb);

        // q path.
        std::vector<float> attn_x_rnd = attn_x;
        for (std::size_t r = 0u; r < rows; ++r) {
            std::vector<float> row(
                attn_x_rnd.begin() + static_cast<std::ptrdiff_t>(r * dim),
                attn_x_rnd.begin() + static_cast<std::ptrdiff_t>((r + 1u) * dim));
            round_fp8_e8m0_32_inplace(row);
            std::copy(row.begin(), row.end(), attn_x_rnd.begin() + static_cast<std::ptrdiff_t>(r * dim));
        }
        std::vector<float> qr_raw = linear_bf16(attn_x_rnd, rows, dim, sw.wq_a, q_lora);
        std::vector<float> qr = rmsnorm_bf16_rows(qr_raw, rows, q_lora, sw.q_norm, eps);
        std::vector<float> qr_rnd = qr;
        for (std::size_t r = 0u; r < rows; ++r) {
            std::vector<float> row(
                qr_rnd.begin() + static_cast<std::ptrdiff_t>(r * q_lora),
                qr_rnd.begin() + static_cast<std::ptrdiff_t>((r + 1u) * q_lora));
            round_fp8_e8m0_32_inplace(row);
            std::copy(row.begin(), row.end(), qr_rnd.begin() + static_cast<std::ptrdiff_t>(r * q_lora));
        }
        std::vector<float> q_flat = linear_bf16(qr_rnd, rows, q_lora, sw.wq_b, heads * hd);
        for (std::size_t r = 0u; r < rows; ++r) {
            std::vector<float> qrow(
                q_flat.begin() + static_cast<std::ptrdiff_t>(r * heads * hd),
                q_flat.begin() + static_cast<std::ptrdiff_t>((r + 1u) * heads * hd));
            ref_rope_apply(qrow, 1u, heads, hd, 64u, anchor_pos + static_cast<std::int64_t>(r), false);
            std::copy(qrow.begin(), qrow.end(), q_flat.begin() + static_cast<std::ptrdiff_t>(r * heads * hd));
        }

        // kv path.
        std::vector<float> wkv_raw = linear_bf16(attn_x_rnd, rows, dim, sw.wkv, hd);
        std::vector<float> kv = rmsnorm_bf16_rows(wkv_raw, rows, hd, sw.kv_norm, eps);
        for (std::size_t r = 0u; r < rows; ++r) {
            std::vector<float> krow(
                kv.begin() + static_cast<std::ptrdiff_t>(r * hd),
                kv.begin() + static_cast<std::ptrdiff_t>((r + 1u) * hd));
            ref_rope_apply(krow, 1u, 1u, hd, 64u, anchor_pos + static_cast<std::int64_t>(r), false);
            std::copy(krow.begin(), krow.end(), kv.begin() + static_cast<std::ptrdiff_t>(r * hd));
        }

        // Bidirectional sparse attention (64-slot tiled online softmax, BF16-rounded P for PV).
        constexpr float kLog2E = 1.4426950408889634f;
        const float scale_log2 = static_cast<float>(1.0 / std::sqrt(512.0)) * kLog2E;
        std::vector<float> attn_o(rows * heads * hd, 0.0f);
        const std::size_t k_padded = ((topk.size() + 63u) / 64u) * 64u;
        std::vector<std::int32_t> topk_pad(k_padded, -1);
        std::copy(topk.begin(), topk.end(), topk_pad.begin());
        for (std::size_t m = 0u; m < rows; ++m) {
            for (std::size_t h = 0u; h < heads; ++h) {
                const float* qh = q_flat.data() + (m * heads + h) * hd;
                float mrun = -std::numeric_limits<float>::infinity();
                float den = 0.0f;
                std::vector<float> acc(hd, 0.0f);
                for (std::size_t tile = 0u; tile < k_padded; tile += 64u) {
                    float scores[64];
                    const float* keys[64];
                    bool valid[64];
                    float tile_tmax = -std::numeric_limits<float>::infinity();
                    for (std::size_t i = 0u; i < 64u; ++i) {
                        const std::int32_t slot = topk_pad[tile + i];
                        const float* kptr = nullptr;
                        if (slot >= 0 && static_cast<std::size_t>(slot) < static_cast<std::size_t>(w.window)) {
                            kptr = ring.kv[s].data() + static_cast<std::size_t>(slot) * hd;
                        } else if (
                            slot >= static_cast<std::int32_t>(w.window) &&
                            slot < static_cast<std::int32_t>(w.window + w.block)) {
                            const std::size_t j = static_cast<std::size_t>(slot) - static_cast<std::size_t>(w.window);
                            kptr = kv.data() + j * hd;
                        }
                        keys[i] = kptr;
                        valid[i] = (kptr != nullptr);
                        if (valid[i]) {
                            const float dot = static_cast<float>(dot_f32(qh, kptr, hd));
                            scores[i] = dot * scale_log2;
                            tile_tmax = std::max(tile_tmax, scores[i]);
                        } else {
                            scores[i] = -std::numeric_limits<float>::infinity();
                        }
                    }
                    const bool has_score = tile_tmax > -std::numeric_limits<float>::infinity();
                    const float m_new = has_score ? std::max(mrun, tile_tmax) : mrun;
                    const float alpha =
                        has_score ? ((mrun == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp2(mrun - m_new))
                                  : 1.0f;
                    den *= alpha;
                    for (std::size_t d = 0u; d < hd; ++d) {
                        acc[d] *= alpha;
                    }
                    mrun = m_new;
                    if (!has_score) {
                        continue;
                    }
                    float ps = 0.0f;
                    for (std::size_t i = 0u; i < 64u; ++i) {
                        if (!valid[i]) {
                            continue;
                        }
                        const float p_val = std::exp2(scores[i] - mrun);
                        ps += p_val;
                        const float p_bf = bf16(p_val);
                        const float* kvrow = keys[i];
                        for (std::size_t d = 0u; d < hd; ++d) {
                            acc[d] += p_bf * kvrow[d];
                        }
                    }
                    den += ps;
                }
                float* out_h = attn_o.data() + (m * heads + h) * hd;
                if (den > 0.0f && std::isfinite(mrun)) {
                    const float inv = softmax_sink_inv(mrun, den, sw.attn_sink[h]);
                    for (std::size_t d = 0u; d < hd; ++d) {
                        out_h[d] = bf16(acc[d] * inv);
                    }
                }
            }
        }

        // Inverse RoPE + wo_a + wo_b.
        for (std::size_t m = 0u; m < rows; ++m) {
            std::vector<float> orow(
                attn_o.begin() + static_cast<std::ptrdiff_t>(m * heads * hd),
                attn_o.begin() + static_cast<std::ptrdiff_t>((m + 1u) * heads * hd));
            ref_rope_apply(orow, 1u, heads, hd, 64u, anchor_pos + static_cast<std::int64_t>(m), true);
            std::copy(orow.begin(), orow.end(), attn_o.begin() + static_cast<std::ptrdiff_t>(m * heads * hd));
        }
        std::vector<float> attn_grp = attn_o;
        for (std::size_t r = 0u; r < rows; ++r) {
            std::vector<float> row(
                attn_grp.begin() + static_cast<std::ptrdiff_t>(r * og * group_in),
                attn_grp.begin() + static_cast<std::ptrdiff_t>((r + 1u) * og * group_in));
            round_fp8_e8m0_32_inplace(row);
            std::copy(row.begin(), row.end(), attn_grp.begin() + static_cast<std::ptrdiff_t>(r * og * group_in));
        }
        std::vector<float> oa(rows * og * ol, 0.0f);
        for (std::size_t r = 0u; r < rows; ++r) {
            for (std::size_t g = 0u; g < og; ++g) {
                const float* a = attn_grp.data() + (r * og + g) * group_in;
                for (std::size_t o = 0u; o < ol; ++o) {
                    const float* wr = sw.wo_a.data() + (g * ol + o) * group_in;
                    oa[(r * og + g) * ol + o] = bf16(static_cast<float>(dot_f32(a, wr, group_in)));
                }
            }
        }
        std::vector<float> oa_flat(rows * og * ol);
        for (std::size_t r = 0u; r < rows; ++r) {
            std::vector<float> row(
                oa.begin() + static_cast<std::ptrdiff_t>(r * og * ol),
                oa.begin() + static_cast<std::ptrdiff_t>((r + 1u) * og * ol));
            round_fp8_e8m0_32_inplace(row);
            std::copy(row.begin(), row.end(), oa_flat.begin() + static_cast<std::ptrdiff_t>(r * og * ol));
        }
        std::vector<float> attn_partial = linear_bf16(oa_flat, rows, og * ol, sw.wo_b, dim);

        // Post-attn hc_post + hc_pre + ffn_norm.
        std::vector<float> streams_post = hc_post(attn_partial, streams_in, attn_post, attn_comb, rows, dim);
        std::vector<float> ffn_hpre = hc_pre(streams_post, attn_pre, rows, dim);
        std::vector<float> ffn_x = rmsnorm_bf16_rows(ffn_hpre, rows, dim, sw.ffn_norm, eps);

        // FFN mixes + router.
        std::vector<float> ffn_mixes = hc_mixes(streams_post, sw.hc_ffn_fn, rows, dim, eps);
        std::vector<float> ffn_pre, ffn_post, ffn_comb;
        hc_split(ffn_mixes, sw.hc_ffn_scale, sw.hc_ffn_base, rows, 1e-6f, 20, ffn_pre, ffn_post, ffn_comb);

        // Shared expert (BF16 activation rounding for BF16 dense weights).
        std::vector<float> ffn_x_rnd = ffn_x;
        for (std::size_t r = 0u; r < rows; ++r) {
            std::vector<float> row(
                ffn_x_rnd.begin() + static_cast<std::ptrdiff_t>(r * dim),
                ffn_x_rnd.begin() + static_cast<std::ptrdiff_t>((r + 1u) * dim));
            round_fp8_e8m0_32_inplace(row);
            std::copy(row.begin(), row.end(), ffn_x_rnd.begin() + static_cast<std::ptrdiff_t>(r * dim));
        }
        std::vector<float> shared_gate = linear_bf16(ffn_x_rnd, rows, dim, sw.shared_w1, inter);
        std::vector<float> shared_up = linear_bf16(ffn_x_rnd, rows, dim, sw.shared_w3, inter);
        std::vector<float> shared_h(rows * inter);
        for (std::size_t i = 0u; i < shared_h.size(); ++i) {
            shared_h[i] = bf16(silu_glu_f32(shared_gate[i], shared_up[i], 10.0f));
        }
        std::vector<float> shared_h_rnd = shared_h;
        for (std::size_t r = 0u; r < rows; ++r) {
            std::vector<float> row(
                shared_h_rnd.begin() + static_cast<std::ptrdiff_t>(r * inter),
                shared_h_rnd.begin() + static_cast<std::ptrdiff_t>((r + 1u) * inter));
            round_fp8_e8m0_32_inplace(row);
            std::copy(row.begin(), row.end(), shared_h_rnd.begin() + static_cast<std::ptrdiff_t>(r * inter));
        }
        std::vector<float> shared_out = linear_bf16(shared_h_rnd, rows, inter, sw.shared_w2, dim);

        // Routed experts: router picks + FP8/MXFP4 grouped GEMM semantics.
        std::vector<float> ffn_partial(rows * dim, 0.0f);
        for (std::size_t r = 0u; r < rows; ++r) {
            const float* xrow = ffn_x.data() + r * dim;
            std::vector<float> scores(experts);
            std::vector<float> biased(experts);
            for (std::size_t e = 0u; e < experts; ++e) {
                const float z = static_cast<float>(dot_f32(xrow, sw.gate_w.data() + e * dim, dim));
                scores[e] = sqrt_softplus(z);
                biased[e] = scores[e] + sw.gate_b[e];
            }
            std::vector<std::size_t> order(experts);
            for (std::size_t i = 0u; i < experts; ++i) {
                order[i] = i;
            }
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                if (biased[a] != biased[b]) {
                    return biased[a] > biased[b];
                }
                return a < b;
            });
            const std::size_t kk = std::min<std::size_t>(static_cast<std::size_t>(w.top_k), experts);
            float sum_w = 0.0f;
            for (std::size_t j = 0u; j < kk; ++j) {
                sum_w += scores[order[j]];
            }
            std::vector<float> xq(dim);
            for (std::size_t i = 0u; i < dim; ++i) {
                xq[i] = xrow[i];
            }
            xq = quantize_fp8_e8m0_32(xq);
            std::vector<float> routed(dim, 0.0f);
            for (std::size_t j = 0u; j < kk; ++j) {
                const std::size_t e = order[j];
                const float pick_w =
                    (kk > 1u) ? (scores[e] / (sum_w + 1e-20f)) * w.route_scale : scores[e] * w.route_scale;
                const float* w1e = sw.w1.data() + e * inter * dim;
                const float* w3e = sw.w3.data() + e * inter * dim;
                const float* w2e = sw.w2.data() + e * dim * inter;
                std::vector<float> h_raw(inter);
                for (std::size_t oi = 0u; oi < inter; ++oi) {
                    const float g = static_cast<float>(dot_f32(xq.data(), w1e + oi * dim, dim));
                    const float u = static_cast<float>(dot_f32(xq.data(), w3e + oi * dim, dim));
                    h_raw[oi] = pick_w * silu_glu_f32(g, u, 10.0f);
                }
                const std::vector<float> hq = quantize_fp8_e8m0_32(h_raw);
                for (std::size_t do_i = 0u; do_i < dim; ++do_i) {
                    routed[do_i] += static_cast<float>(dot_f32(hq.data(), w2e + do_i * inter, inter));
                }
            }
            for (std::size_t d = 0u; d < dim; ++d) {
                const float routed_bf = bf16(routed[d]);
                ffn_partial[r * dim + d] = bf16(shared_out[r * dim + d] + routed_bf);
            }
        }

        if (s + 1u < 3u) {
            std::vector<float> next_streams = hc_post(ffn_partial, streams_post, ffn_post, ffn_comb, rows, dim);
            res.stage_out[s] = next_streams;
            const auto& next_sw = w.stages[s + 1u];
            std::vector<float> next_hpre = hc_pre(next_streams, ffn_pre, rows, dim);
            attn_x = rmsnorm_bf16_rows(next_hpre, rows, dim, next_sw.attn_norm, eps);
            streams = std::move(next_streams);
        } else {
            std::vector<float> streams_final = hc_post(ffn_partial, streams_post, ffn_post, ffn_comb, rows, dim);
            res.stage_out[s] = streams_final;
            std::vector<float> hpre_final = hc_pre(streams_final, ffn_pre, rows, dim);
            res.h_pre_norm_step = hpre_final;
        }
    }

    // output_norm -> BF16 -> lm_head (single shared head, ws=1 full vocab).
    std::vector<float> normed(rows * dim);
    for (std::size_t r = 0u; r < rows; ++r) {
        std::vector<float> row = rmsnorm_f32_input(res.h_pre_norm_step.data() + r * dim, dim, w.output_norm, eps);
        for (std::size_t d = 0u; d < dim; ++d) {
            normed[r * dim + d] = bf16(row[d]);
        }
    }
    std::vector<float> base_bf16 = linear_bf16(normed, rows, dim, w.output_weight, vocab);
    res.base_logits = base_bf16;

    // 5-step Markov + confidence.
    std::int32_t prev_tok = anchor_token;
    for (std::size_t step = 0u; step < rows; ++step) {
        const float* w1 = w.markov_w1.data() + static_cast<std::size_t>(prev_tok) * mr;
        const float* hp = res.h_pre_norm_step.data() + step * dim;
        double conf = dot_f32(hp, w.conf_proj.data(), dim);
        conf += dot_f32(w1, w.conf_proj.data() + dim, mr);
        res.conf_logits[step] = static_cast<float>(conf);

        std::vector<float> logits(vocab);
        for (std::size_t v = 0u; v < vocab; ++v) {
            const float corr = static_cast<float>(dot_f32(w1, w.markov_w2.data() + v * mr, mr));
            logits[v] = res.base_logits[step * vocab + v] + corr;
            res.markov_logits[step * vocab + v] = logits[v];
        }
        std::int32_t top1 = 0;
        std::int32_t top2 = -1;
        for (std::size_t v = 1u; v < vocab; ++v) {
            if (logits[v] > logits[static_cast<std::size_t>(top1)]) {
                top1 = static_cast<std::int32_t>(v);
            }
        }
        float t1 = logits[static_cast<std::size_t>(top1)];
        float t2 = -std::numeric_limits<float>::infinity();
        for (std::size_t v = 0u; v < vocab; ++v) {
            if (static_cast<std::int32_t>(v) == top1) {
                continue;
            }
            const float lv = logits[v];
            if (top2 < 0 || lv > t2) {
                top2 = static_cast<std::int32_t>(v);
                t2 = lv;
            }
        }
        res.tokens[step] = top1;
        res.top2_margins[step] = t1 - t2;
        prev_tok = top1;
    }
    return res;
}

}  // namespace amiom::test::models
