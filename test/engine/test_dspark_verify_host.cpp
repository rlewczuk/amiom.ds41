// SPDX-License-Identifier: Apache-2.0

// Pure-host exact point-mass sample-and-match verifier: independent oracle sampler from the Spec pipeline,
// hand-checked validation/loop boundaries, multi-step window-split parity (DSpark-on vs DSpark-off), zero
// suffix RNG consumption, and multi-sample target-distribution chi-square/TVD checks.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "amiom/dense/sampling_types.hpp"
#include "amiom/engine/dspark_verify.hpp"
#include "dense/sampling.hpp"

namespace {

using amiom::dense::kGreedyTemperatureEps;
using amiom::dense::kTargetSamplingDomain;
using amiom::dense::Penalties;
using amiom::dense::sample_key;
using amiom::dense::sample_logits;
using amiom::dense::Sampling;
using amiom::engine::sample_target_row;
using amiom::engine::verify_sample_and_match;
using amiom::engine::VerifyInput;
using amiom::engine::VerifyOutcome;

// Independent splitmix64 (from the published algorithm), never calling the production generator.
std::uint64_t splitmix64(std::uint64_t x) {
    std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

std::uint64_t oracle_key(std::uint64_t seed, std::int64_t position, std::uint64_t domain) {
    const std::uint64_t base = seed ^ splitmix64(static_cast<std::uint64_t>(position));
    return splitmix64(domain == 0 ? base : base ^ splitmix64(domain));
}

bool mask_allows(std::span<const std::uint64_t> mask, std::size_t id) {
    return mask.empty() || ((mask[id / 64] >> (id % 64)) & 1ULL) != 0;
}

// Independent implementation of the Spec pipeline (minimum double arithmetic order: scale, min_p, top_k sorted,
// softmax summed in ID order, top_p prefix, counter draw with oracle_key in the target domain).
std::int32_t oracle_sample(
    std::span<const float> logits, const Sampling& s, std::int64_t position, std::span<const std::uint64_t> mask) {
    const std::size_t n = logits.size();
    std::vector<std::size_t> ids;
    ids.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (mask_allows(mask, i)) {
            ids.push_back(i);
        }
    }
    REQUIRE_FALSE(ids.empty());
    if (s.temperature < kGreedyTemperatureEps || s.top_k == 1) {
        std::size_t best = ids.front();
        for (const std::size_t id : ids) {
            if (logits[id] > logits[best]) {
                best = id;
            }
        }
        return static_cast<std::int32_t>(best);
    }
    std::vector<double> l(n, 0.0);
    for (const std::size_t id : ids) {
        l[id] = static_cast<double>(logits[id]) / static_cast<double>(s.temperature);
    }
    if (s.min_p > 0.0f) {
        double max_scaled = l[ids.front()];
        for (const std::size_t id : ids) {
            max_scaled = std::max(max_scaled, l[id]);
        }
        const double threshold = max_scaled + std::log(static_cast<double>(s.min_p));
        std::vector<std::size_t> kept;
        kept.reserve(ids.size());
        for (const std::size_t id : ids) {
            if (l[id] >= threshold) {
                kept.push_back(id);
            }
        }
        ids = std::move(kept);
    }
    std::sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
    if (s.top_k > 0 && static_cast<std::size_t>(s.top_k) < ids.size()) {
        ids.resize(static_cast<std::size_t>(s.top_k));
    }
    std::vector<double> w(n, 0.0);
    std::sort(ids.begin(), ids.end());
    double max_scaled = l[ids.front()];
    for (const std::size_t id : ids) {
        max_scaled = std::max(max_scaled, l[id]);
    }
    double sum = 0.0;
    for (const std::size_t id : ids) {
        w[id] = std::exp(l[id] - max_scaled);
        sum += w[id];
    }
    std::vector<std::size_t> order = ids;
    std::sort(
        order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return w[a] != w[b] ? w[a] > w[b] : a < b; });
    std::size_t keep = order.size();
    if (s.top_p < 1.0f) {
        const double target = static_cast<double>(s.top_p) * sum;
        double cum = 0.0;
        keep = 0;
        while (keep < order.size() && cum < target) {
            cum += w[order[keep++]];
        }
        std::vector<std::size_t> kept(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep));
        std::sort(kept.begin(), kept.end());
        sum = 0.0;
        for (const std::size_t id : kept) {
            sum += w[id];
        }
    }
    const double u =
        static_cast<double>(splitmix64(oracle_key(s.seed, position, kTargetSamplingDomain)) >> 11) * 0x1p-53;
    const double target = u * sum;
    double cum = 0.0;
    for (std::size_t j = 0; j < keep; ++j) {
        cum += w[order[j]];
        if (cum > target) {
            return static_cast<std::int32_t>(order[j]);
        }
    }
    return static_cast<std::int32_t>(order[keep - 1]);
}

// Deterministic per-position logits over `vocab`: varied values with a position-dependent bump.
std::vector<float> position_logits(std::int64_t position, std::size_t vocab) {
    std::vector<float> v(vocab);
    for (std::size_t i = 0; i < vocab; ++i) {
        const std::uint64_t h = splitmix64(
            static_cast<std::uint64_t>(position) ^ (0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(i + 1)));
        v[i] = static_cast<float>(h % 5000) / 1000.0f - 2.5f;
    }
    const std::size_t bump =
        static_cast<std::size_t>(splitmix64(static_cast<std::uint64_t>(position) + 12345ULL) % vocab);
    v[bump] += 2.5f;
    return v;
}

// Per-position row mask: every third position constrained to a non-empty pseudo-random subset.
std::vector<std::uint64_t> position_mask(std::int64_t position, std::size_t vocab) {
    if (position % 3 != 1) {
        return {};
    }
    std::vector<std::uint64_t> m((vocab + 63) / 64, 0);
    bool any = false;
    for (std::size_t i = 0; i < vocab; ++i) {
        const std::uint64_t h = splitmix64(static_cast<std::uint64_t>(position) * 131ULL + i);
        if ((h & 1ULL) != 0) {
            m[i / 64] |= std::uint64_t{1} << (i % 64);
            any = true;
        }
    }
    if (!any) {
        m[0] |= 1ULL;
    }
    return m;
}

int32_t oracle_token_at(std::int64_t position, const Sampling& s, std::size_t vocab) {
    const std::vector<float> logits = position_logits(position, vocab);
    const std::vector<std::uint64_t> mask = position_mask(position, vocab);
    return oracle_sample(logits, s, position, mask);
}

std::vector<int32_t> oracle_sequence(
    std::int64_t start,
    const Sampling& s,
    std::size_t vocab,
    int budget,
    const std::vector<int32_t>& stops,
    bool& stop_hit) {
    std::vector<int32_t> out;
    stop_hit = false;
    for (int i = 0; i < budget; ++i) {
        const int32_t tok = oracle_token_at(start + i, s, vocab);
        out.push_back(tok);
        if (std::find(stops.begin(), stops.end(), tok) != stops.end()) {
            stop_hit = true;
            break;
        }
    }
    return out;
}

struct Window {
    std::vector<int32_t> drafts;
    std::vector<float> logits;
    std::vector<std::vector<std::uint64_t>> masks;
    std::vector<std::span<const std::uint64_t>> mask_spans;
};

// Build a 1+k window at abs_pos with oracle-derived drafts under `mode` (0 all match, 1 partial match, 2 wrong).
Window build_window(
    std::int64_t abs_pos,
    const Sampling& s,
    std::size_t vocab,
    int k,
    int mode,
    const std::vector<int32_t>& oracle_tokens) {
    Window w;
    w.drafts.resize(static_cast<std::size_t>(k));
    w.logits.reserve(static_cast<std::size_t>(k + 1) * vocab);
    w.masks.resize(static_cast<std::size_t>(k) + 1u);
    for (int i = 0; i <= k; ++i) {
        const std::vector<float> row = position_logits(abs_pos + i, vocab);
        w.logits.insert(w.logits.end(), row.begin(), row.end());
        w.masks[static_cast<std::size_t>(i)] = position_mask(abs_pos + i, vocab);
    }
    const auto tok_at = [&](std::int64_t j) {
        const std::size_t idx = static_cast<std::size_t>(j - abs_pos);
        return oracle_tokens[idx];
    };
    for (int i = 0; i < k; ++i) {
        const int32_t expected = tok_at(abs_pos + i);
        int32_t d = expected;
        if (mode == 1) {
            const int match = static_cast<int>(
                (static_cast<std::uint64_t>(abs_pos) + static_cast<std::uint64_t>(i)) %
                static_cast<std::uint64_t>(k + 1));
            if (i >= match) {
                d = (expected + 1) % static_cast<int32_t>(vocab);
            }
        } else if (mode == 2) {
            d = (expected + 1) % static_cast<int32_t>(vocab);
        }
        w.drafts[static_cast<std::size_t>(i)] = d;
    }
    w.mask_spans.reserve(w.masks.size());
    for (const auto& row : w.masks) {
        w.mask_spans.emplace_back(row);
    }
    (void)s;
    return w;
}

VerifyOutcome run_window(
    const Window& w,
    std::int64_t abs_pos,
    const Sampling& s,
    std::size_t vocab,
    int budget,
    const std::vector<int32_t>& stops) {
    VerifyInput in;
    in.anchor_token = 0;
    in.draft_tokens = w.drafts;
    in.target_logits = w.logits;
    in.vocab_size = vocab;
    in.sampling = s;
    in.abs_emitted_pos = abs_pos;
    in.row_masks = w.mask_spans;
    in.stop_tokens = stops;
    in.remaining_max_tokens = budget;
    return verify_sample_and_match(in);
}

std::vector<int32_t> dspark_sequence(
    std::int64_t start,
    const Sampling& s,
    std::size_t vocab,
    int budget,
    const std::vector<int32_t>& stops,
    std::span<const int> ks,
    bool check_invariants,
    bool& stop_hit) {
    std::vector<int32_t> out;
    stop_hit = false;
    std::int64_t pos = start;
    int remaining = budget;
    std::size_t wi = 0;
    while (remaining > 0) {
        const int k = ks[wi % ks.size()];
        const int mode = static_cast<int>(wi % 3);
        // Oracle tokens for the window's draft derivation (positions start .. start + remaining - 1).
        std::vector<int32_t> oracle_tokens;
        oracle_tokens.reserve(static_cast<std::size_t>(k) + 1u);
        for (int i = 0; i <= k; ++i) {
            oracle_tokens.push_back(oracle_token_at(pos + i, s, vocab));
        }
        const Window w = build_window(pos, s, vocab, k, mode, oracle_tokens);
        const VerifyOutcome o = run_window(w, pos, s, vocab, remaining, stops);
        if (check_invariants) {
            CHECK(o.accepted_inputs == static_cast<int32_t>(o.emitted_tokens.size()));
            CHECK(o.accepted_drafts == o.accepted_inputs - 1);
            CHECK(o.emitted_tokens.size() <= static_cast<std::size_t>(k + 1));
            CHECK(o.emitted_tokens.size() <= static_cast<std::size_t>(remaining));
        }
        out.insert(out.end(), o.emitted_tokens.begin(), o.emitted_tokens.end());
        remaining -= static_cast<int>(o.emitted_tokens.size());
        pos += static_cast<std::int64_t>(o.emitted_tokens.size());
        if (o.stop_hit) {
            stop_hit = true;
            break;
        }
        ++wi;
    }
    return out;
}

// Regularized upper incomplete gamma Q(a, x) and a pooled chi-square test (expected count >= 5 per bin).
double gamma_q(double a, double x) {
    if (x <= 0) {
        return 1.0;
    }
    const double lead = (a * std::log(x)) - x - std::lgamma(a);
    if (x < a + 1) {
        double term = 1.0 / a, sum = term;
        for (int k = 1; k < 10'000 && std::abs(term) > std::abs(sum) * 1e-16; ++k) {
            term *= x / (a + k);
            sum += term;
        }
        return 1.0 - (sum * std::exp(lead));
    }
    constexpr double tiny = 1e-300;
    double b = x + 1 - a, c = 1 / tiny, d = 1 / b, h = d;
    for (int i = 1; i < 10'000; ++i) {
        const double an = -i * (i - a);
        b += 2;
        d = (an * d) + b;
        d = std::abs(d) < tiny ? tiny : d;
        c = b + (an / c);
        c = std::abs(c) < tiny ? tiny : c;
        d = 1 / d;
        const double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1) < 1e-16) {
            break;
        }
    }
    return std::exp(lead) * h;
}

struct ChiSquareResult {
    double statistic;
    int df;
    double p;
};

ChiSquareResult chi_square_counts(
    std::span<const std::int64_t> counts, std::span<const double> prob, std::int64_t draws) {
    std::vector<std::pair<double, double>> bins;
    double rest_e = 0, rest_o = 0;
    for (std::size_t i = 0; i < prob.size(); ++i) {
        const double e = prob[i] * static_cast<double>(draws);
        if (e >= 5.0) {
            bins.emplace_back(e, static_cast<double>(counts[i]));
        } else {
            rest_e += e;
            rest_o += static_cast<double>(counts[i]);
        }
    }
    if (rest_e >= 5.0 || bins.empty()) {
        bins.emplace_back(rest_e, rest_o);
    } else {
        auto smallest = std::min_element(bins.begin(), bins.end());
        smallest->first += rest_e;
        smallest->second += rest_o;
    }
    double x = 0;
    for (const auto& [e, o] : bins) {
        x += (o - e) * (o - e) / e;
    }
    const int df = static_cast<int>(bins.size()) - 1;
    return {x, df, df == 0 ? 1.0 : gamma_q(df / 2.0, x / 2.0)};
}

double total_variation(std::span<const std::int64_t> counts, std::span<const double> prob, std::int64_t draws) {
    double sum = 0;
    for (std::size_t i = 0; i < prob.size(); ++i) {
        sum += std::abs(static_cast<double>(counts[i]) / static_cast<double>(draws) - prob[i]);
    }
    return 0.5 * sum;
}

// Exact filtered distribution from the Spec definition, independent of production sampling.
std::vector<double> oracle_distribution(
    std::span<const float> logits, const Sampling& s, std::span<const std::uint64_t> mask) {
    const std::size_t n = logits.size();
    REQUIRE(s.temperature >= kGreedyTemperatureEps);
    REQUIRE(s.top_k != 1);
    std::vector<std::size_t> ids;
    for (std::size_t i = 0; i < n; ++i) {
        if (mask_allows(mask, i)) {
            ids.push_back(i);
        }
    }
    REQUIRE_FALSE(ids.empty());
    std::vector<double> l(n, 0.0);
    for (const std::size_t id : ids) {
        l[id] = static_cast<double>(logits[id]) / static_cast<double>(s.temperature);
    }
    if (s.min_p > 0.0f) {
        double max_scaled = l[ids.front()];
        for (const std::size_t id : ids) {
            max_scaled = std::max(max_scaled, l[id]);
        }
        const double threshold = max_scaled + std::log(static_cast<double>(s.min_p));
        std::vector<std::size_t> kept;
        for (const std::size_t id : ids) {
            if (l[id] >= threshold) {
                kept.push_back(id);
            }
        }
        ids = std::move(kept);
    }
    std::sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
    if (s.top_k > 0 && static_cast<std::size_t>(s.top_k) < ids.size()) {
        ids.resize(static_cast<std::size_t>(s.top_k));
    }
    std::sort(ids.begin(), ids.end());
    double max_scaled = l[ids.front()];
    for (const std::size_t id : ids) {
        max_scaled = std::max(max_scaled, l[id]);
    }
    std::vector<double> w(n, 0.0);
    double sum = 0;
    for (const std::size_t id : ids) {
        w[id] = std::exp(l[id] - max_scaled);
        sum += w[id];
    }
    std::vector<double> p(n, 0.0);
    for (const std::size_t id : ids) {
        p[id] = w[id] / sum;
    }
    if (s.top_p < 1.0f) {
        std::vector<std::size_t> order = ids;
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return w[a] != w[b] ? w[a] > w[b] : a < b;
        });
        const double target = static_cast<double>(s.top_p) * sum;
        double cum = 0;
        std::size_t keep = 0;
        while (keep < order.size() && cum < target) {
            cum += w[order[keep++]];
        }
        double kept_sum = 0;
        std::fill(p.begin(), p.end(), 0.0);
        for (std::size_t j = 0; j < keep; ++j) {
            kept_sum += w[order[j]];
        }
        for (std::size_t j = 0; j < keep; ++j) {
            p[order[j]] = w[order[j]] / kept_sum;
        }
    }
    return p;
}

std::vector<std::uint64_t> mask_excluding(std::size_t vocab, std::initializer_list<std::size_t> excluded) {
    std::vector<std::uint64_t> m((vocab + 63) / 64, ~std::uint64_t{0});
    for (const std::size_t id : excluded) {
        if (id < vocab) {
            m[id / 64] &= ~(std::uint64_t{1} << (id % 64));
        }
    }
    return m;
}

// Drive verify_sample_and_match until `draws` target draws are collected, cycling k = 0..5 and biased/adversarial/
// random draft proposals. Every emitted token is a draw at consecutive absolute positions 0..total-1.
std::vector<std::int64_t> collect_draws(
    std::span<const float> logits,
    std::span<const std::uint64_t> mask,
    const Sampling& s,
    std::int64_t draws,
    std::int64_t& total_out) {
    const std::size_t vocab = logits.size();
    constexpr int kMaxK = 5;
    std::vector<float> repeated(static_cast<std::size_t>(kMaxK + 1) * vocab);
    for (int row = 0; row <= kMaxK; ++row) {
        std::copy(logits.begin(), logits.end(), repeated.begin() + static_cast<std::ptrdiff_t>(row * vocab));
    }
    const bool masked = !mask.empty();
    std::vector<std::span<const std::uint64_t>> mask_rows(kMaxK + 1, mask);
    std::size_t argmax_id = 0;
    for (std::size_t i = 1; i < vocab; ++i) {
        if (logits[i] > logits[argmax_id]) {
            argmax_id = i;
        }
    }
    const int32_t wrong_id = static_cast<int32_t>((argmax_id + 1) % vocab);
    std::vector<std::int64_t> counts(vocab, 0);
    std::int64_t total = 0;
    std::size_t call = 0;
    while (total < draws) {
        const int k = static_cast<int>(call % static_cast<std::size_t>(kMaxK + 1));
        const int pattern = static_cast<int>((call / static_cast<std::size_t>(kMaxK + 1)) % 3);
        std::vector<std::int32_t> drafts;
        drafts.reserve(static_cast<std::size_t>(k));
        for (int i = 0; i < k; ++i) {
            int32_t d = 0;
            if (pattern == 0) {
                d = static_cast<int32_t>(argmax_id);  // biased: concentrated on the mode
            } else if (pattern == 1) {
                d = (i % 2 == 0) ? wrong_id : static_cast<int32_t>(argmax_id);  // adversarial: fixed wrong/argmax
            } else {
                d = static_cast<int32_t>(
                    splitmix64(
                        (static_cast<std::uint64_t>(call) * 0x9E3779B97F4A7C15ULL) + static_cast<std::uint64_t>(i)) %
                    vocab);  // random
            }
            drafts.push_back(d);
        }
        VerifyInput in;
        in.anchor_token = static_cast<int32_t>(call % vocab);
        in.draft_tokens = drafts;
        in.target_logits = std::span<const float>(repeated.data(), static_cast<std::size_t>(k + 1) * vocab);
        in.vocab_size = vocab;
        in.sampling = s;
        in.abs_emitted_pos = total;
        if (masked) {
            in.row_masks =
                std::span<const std::span<const std::uint64_t>>(mask_rows.data(), static_cast<std::size_t>(k + 1));
        }
        in.stop_tokens = {};
        in.remaining_max_tokens = 100;
        const VerifyOutcome o = verify_sample_and_match(in);
        CHECK(o.accepted_inputs == static_cast<int32_t>(o.emitted_tokens.size()));
        CHECK(o.accepted_drafts == o.accepted_inputs - 1);
        CHECK_FALSE(o.stop_hit);
        CHECK_FALSE(o.emitted_tokens.empty());
        CHECK(o.emitted_tokens.size() <= static_cast<std::size_t>(k + 1));
        for (const std::int32_t tok : o.emitted_tokens) {
            REQUIRE(tok >= 0);
            REQUIRE(tok < static_cast<std::int32_t>(vocab));
            ++counts[static_cast<std::size_t>(tok)];
            ++total;
        }
        ++call;
    }
    total_out = total;
    return counts;
}

void set_bit(std::vector<std::uint64_t>& m, std::size_t id) { m[id / 64] |= std::uint64_t{1} << (id % 64); }

}  // namespace

TEST_CASE("host_dspark_verify: validation rejects bad sizes and mask word counts") {
    const std::size_t vocab = 100;
    const std::vector<float> logits(3 * vocab, 0.0f);  // rows for k = 2
    const std::vector<std::int32_t> drafts{1, 2};
    const std::vector<std::uint64_t> good_mask((vocab + 63) / 64, ~std::uint64_t{0});

    auto valid = [&] {
        VerifyInput in;
        in.anchor_token = 0;
        in.draft_tokens = drafts;
        in.target_logits = logits;
        in.vocab_size = vocab;
        in.sampling = Sampling{.temperature = 1.0f, .seed = 1};
        in.abs_emitted_pos = 0;
        in.row_masks = {};
        in.stop_tokens = {};
        in.remaining_max_tokens = 8;
        return in;
    };

    auto ok = valid();
    CHECK_NOTHROW(verify_sample_and_match(ok));

    {
        auto in = valid();
        in.vocab_size = 0;
        CHECK_THROWS_AS(verify_sample_and_match(in), std::invalid_argument);
    }
    {
        auto in = valid();
        in.target_logits = std::span<const float>(logits.data(), logits.size() - 1);
        CHECK_THROWS_AS(verify_sample_and_match(in), std::invalid_argument);
    }
    {
        auto in = valid();
        in.target_logits = std::span<const float>(logits.data(), logits.size() + vocab);
        CHECK_THROWS_AS(verify_sample_and_match(in), std::invalid_argument);
    }
    {
        auto in = valid();
        in.target_logits = {};
        CHECK_THROWS_AS(verify_sample_and_match(in), std::invalid_argument);
    }
    {
        auto in = valid();
        in.target_logits = std::span<const float>(logits.data(), 2 * vocab);
        CHECK_THROWS_AS(verify_sample_and_match(in), std::invalid_argument);
    }
    {
        auto in = valid();
        std::vector<std::span<const std::uint64_t>> masks(2, good_mask);
        in.row_masks = masks;
        CHECK_THROWS_AS(verify_sample_and_match(in), std::invalid_argument);
    }
    {
        auto in = valid();
        std::vector<std::vector<std::uint64_t>> seen(3, good_mask);
        std::vector<std::span<const std::uint64_t>> masks;
        masks.reserve(seen.size());
        for (const auto& m : seen) {
            masks.emplace_back(m);
        }
        in.row_masks = masks;
        CHECK_NOTHROW(verify_sample_and_match(in));
    }
    {
        auto in = valid();
        std::vector<std::vector<std::uint64_t>> seen(3);
        seen[0] = std::vector<std::uint64_t>(1, 1ULL);  // wrong: vocab 100 needs 2 words
        seen[1] = {};
        seen[2] = good_mask;
        std::vector<std::span<const std::uint64_t>> masks;
        masks.reserve(seen.size());
        for (const auto& m : seen) {
            masks.emplace_back(m);
        }
        in.row_masks = masks;
        CHECK_THROWS_AS(verify_sample_and_match(in), std::invalid_argument);
    }
    // An all-zero mask is structurally valid; its error surfaces only if that row is sampled.
    {
        auto in = valid();
        std::vector<std::vector<std::uint64_t>> seen(3, std::vector<std::uint64_t>((vocab + 63) / 64, 0ULL));
        std::vector<std::span<const std::uint64_t>> masks;
        masks.reserve(seen.size());
        for (const auto& m : seen) {
            masks.emplace_back(m);
        }
        in.row_masks = masks;
        CHECK_THROWS_AS(verify_sample_and_match(in), std::invalid_argument);
    }
}

TEST_CASE("host_dspark_verify: remaining_max_tokens <= 0 returns an empty outcome after size checks") {
    const std::size_t vocab = 8;
    const std::vector<float> logits(4 * vocab, 0.0f);
    const std::vector<std::int32_t> drafts{1, 2, 3};
    const std::vector<std::int32_t> stops{0, 1};
    const std::vector<std::uint64_t> zero_mask((vocab + 63) / 64, 0ULL);
    std::vector<std::vector<std::uint64_t>> masks(4, zero_mask);
    std::vector<std::span<const std::uint64_t>> mask_spans;
    mask_spans.reserve(masks.size());
    for (const auto& m : masks) {
        mask_spans.emplace_back(m);
    }
    for (const std::int32_t remaining : {0, -1, -100}) {
        CAPTURE(remaining);
        VerifyInput in;
        in.anchor_token = 7;
        in.draft_tokens = drafts;
        in.target_logits = logits;
        in.vocab_size = vocab;
        in.sampling = Sampling{.temperature = 0.7f, .seed = 3};
        in.abs_emitted_pos = 11;
        in.row_masks = mask_spans;  // all-zero masks: not sampled, so no error
        in.stop_tokens = stops;
        in.remaining_max_tokens = remaining;
        const VerifyOutcome o = verify_sample_and_match(in);
        CHECK(o.emitted_tokens.empty());
        CHECK(o.accepted_inputs == 0);
        CHECK(o.accepted_drafts == 0);
        CHECK_FALSE(o.stop_hit);
    }
    // Structural validation still runs before the early return.
    {
        VerifyInput in;
        in.target_logits = logits;
        in.vocab_size = vocab;
        in.draft_tokens = drafts;
        in.target_logits = std::span<const float>(logits.data(), 2 * vocab);
        in.remaining_max_tokens = 0;
        CHECK_THROWS_AS(verify_sample_and_match(in), std::invalid_argument);
    }
}

TEST_CASE("host_dspark_verify: remaining_max_tokens 1 and 2 boundaries and k = 0 single-row decode") {
    const std::size_t vocab = 16;
    const Sampling greedy{.temperature = 0.0f};
    const std::vector<int32_t> tokens{
        oracle_token_at(0, greedy, vocab),
        oracle_token_at(1, greedy, vocab),
        oracle_token_at(2, greedy, vocab),
        oracle_token_at(3, greedy, vocab),
        oracle_token_at(4, greedy, vocab),
        oracle_token_at(5, greedy, vocab)};
    Window full = build_window(0, greedy, vocab, 5, 0, tokens);
    // k = 0: single-row decode.
    {
        Window one;
        const std::vector<float> row = position_logits(0, vocab);
        one.logits = row;
        one.drafts = {};
        one.masks = {position_mask(0, vocab)};
        one.mask_spans = {std::span<const std::uint64_t>(one.masks[0])};
        const VerifyOutcome o = run_window(one, 0, greedy, vocab, 10, {});
        CHECK(o.emitted_tokens == std::vector<int32_t>{tokens[0]});
        CHECK(o.accepted_inputs == 1);
        CHECK(o.accepted_drafts == 0);
        CHECK_FALSE(o.stop_hit);
    }
    // remaining 1: only row 0 emitted, no draft accepted even though all drafts match.
    {
        const VerifyOutcome o = run_window(full, 0, greedy, vocab, 1, {});
        CHECK(o.emitted_tokens == std::vector<int32_t>{tokens[0]});
        CHECK(o.accepted_inputs == 1);
        CHECK(o.accepted_drafts == 0);
        CHECK_FALSE(o.stop_hit);
    }
    // remaining 2: row 0 matches draft 0 (accepted_inputs = 2), row 1 emitted, stops at the budget.
    {
        const VerifyOutcome o = run_window(full, 0, greedy, vocab, 2, {});
        CHECK(o.emitted_tokens == std::vector<int32_t>{tokens[0], tokens[1]});
        CHECK(o.accepted_inputs == 2);
        CHECK(o.accepted_drafts == 1);
        CHECK_FALSE(o.stop_hit);
    }
}

TEST_CASE("host_dspark_verify: full, partial and zero acceptance counts with poisoned rejected suffix") {
    const std::size_t vocab = 16;
    const Sampling greedy{.temperature = 0.0f};
    const Sampling stochastic{.temperature = 0.9f, .top_k = 8, .seed = 42, .min_p = 0.1f};
    for (const Sampling& s : {greedy, stochastic}) {
        CAPTURE(s.temperature);
        std::vector<int32_t> tokens;
        for (int i = 0; i <= 5; ++i) {
            tokens.push_back(oracle_token_at(20 + i, s, vocab));
        }
        // Full acceptance: k = 4, all four drafts match, row 4 is the extra target draw.
        {
            Window w = build_window(20, s, vocab, 4, 0, tokens);
            const VerifyOutcome o = run_window(w, 20, s, vocab, 10, {});
            CHECK(o.emitted_tokens == std::vector<int32_t>(tokens.begin(), tokens.begin() + 5));
            CHECK(o.accepted_inputs == 5);
            CHECK(o.accepted_drafts == 4);
            CHECK_FALSE(o.stop_hit);
        }
        // Partial acceptance at j = 1, 2, 3: rows past j are poisoned with non-finite logits and must not be sampled.
        for (int j = 1; j <= 3; ++j) {
            CAPTURE(j);
            Window w = build_window(20, s, vocab, 4, 0, tokens);
            for (int i = j; i < 4; ++i) {
                w.drafts[static_cast<std::size_t>(i)] =
                    (tokens[static_cast<std::size_t>(i)] + 1) % static_cast<int32_t>(vocab);
            }
            for (int row = j + 1; row <= 4; ++row) {
                for (std::size_t v = 0; v < vocab; ++v) {
                    const std::size_t idx = static_cast<std::size_t>(row) * vocab + v;
                    w.logits[idx] = (row % 2 == 0) ? std::numeric_limits<float>::quiet_NaN()
                                                   : std::numeric_limits<float>::infinity();
                }
            }
            const VerifyOutcome o = run_window(w, 20, s, vocab, 10, {});
            CHECK(o.emitted_tokens == std::vector<int32_t>(tokens.begin(), tokens.begin() + j + 1));
            CHECK(o.accepted_inputs == j + 1);
            CHECK(o.accepted_drafts == j);
            CHECK_FALSE(o.stop_hit);
        }
        // Zero acceptance: draft 0 wrong; rows 1..4 poisoned.
        {
            Window w = build_window(20, s, vocab, 4, 2, tokens);
            for (int row = 1; row <= 4; ++row) {
                for (std::size_t v = 0; v < vocab; ++v) {
                    w.logits[static_cast<std::size_t>(row) * vocab + v] = std::numeric_limits<float>::quiet_NaN();
                }
            }
            const VerifyOutcome o = run_window(w, 20, s, vocab, 10, {});
            CHECK(o.emitted_tokens == std::vector<int32_t>{tokens[0]});
            CHECK(o.accepted_inputs == 1);
            CHECK(o.accepted_drafts == 0);
            CHECK_FALSE(o.stop_hit);
        }
    }
}

TEST_CASE("host_dspark_verify: stop token at row 0 or later stops immediately and never samples later rows") {
    const std::size_t vocab = 16;
    const Sampling greedy{.temperature = 0.0f};
    std::vector<int32_t> tokens;
    for (int i = 0; i <= 4; ++i) {
        tokens.push_back(oracle_token_at(40 + i, greedy, vocab));
    }
    // Stop at row 0: one emitted token, stop_hit, later rows poisoned.
    {
        Window w = build_window(40, greedy, vocab, 4, 0, tokens);
        for (int row = 1; row <= 4; ++row) {
            for (std::size_t v = 0; v < vocab; ++v) {
                w.logits[static_cast<std::size_t>(row) * vocab + v] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        const VerifyOutcome o = run_window(w, 40, greedy, vocab, 10, std::vector<int32_t>{tokens[0]});
        CHECK(o.emitted_tokens == std::vector<int32_t>{tokens[0]});
        CHECK(o.accepted_inputs == 1);
        CHECK(o.accepted_drafts == 0);
        CHECK(o.stop_hit);
    }
    // Stop at row 2: first two drafts accepted, row 2 emits the stop token, rows 3-4 poisoned.
    {
        Window w = build_window(40, greedy, vocab, 4, 0, tokens);
        for (int row = 3; row <= 4; ++row) {
            for (std::size_t v = 0; v < vocab; ++v) {
                w.logits[static_cast<std::size_t>(row) * vocab + v] = std::numeric_limits<float>::infinity();
            }
        }
        const VerifyOutcome o = run_window(w, 40, greedy, vocab, 10, std::vector<int32_t>{tokens[2]});
        CHECK(o.emitted_tokens == std::vector<int32_t>{tokens[0], tokens[1], tokens[2]});
        CHECK(o.accepted_inputs == 3);
        CHECK(o.accepted_drafts == 2);
        CHECK(o.stop_hit);
    }
}

TEST_CASE("host_dspark_verify: multi-step DSpark-on vs DSpark-off sequence parity across settings") {
    constexpr std::size_t vocab = 24;
    const std::vector<Sampling> settings{
        Sampling{.temperature = 0.0f, .seed = 1},
        Sampling{.temperature = 1e-6f, .seed = 2},
        Sampling{.temperature = 1.0f, .seed = 3},
        Sampling{.temperature = 1.0f, .top_k = 1, .seed = 4},
        Sampling{.temperature = 0.85f, .seed = 5, .min_p = 0.1f},
        Sampling{.temperature = 0.9f, .top_p = 0.9f, .top_k = 8, .seed = 6, .min_p = 0.05f},
        Sampling{.temperature = 0.7f, .top_p = 0.95f, .top_k = 12, .seed = 7, .min_p = 0.02f},
    };
    const std::array<int, 1> only_zero{0};
    const std::array<int, 1> only_one{1};
    const std::array<int, 1> only_two{2};
    const std::array<int, 1> only_five{5};
    const std::array<int, 6> cycling{5, 4, 3, 2, 1, 0};
    const std::vector<std::span<const int>> k_plans{
        std::span<const int>(only_zero),
        std::span<const int>(only_one),
        std::span<const int>(only_two),
        std::span<const int>(only_five),
        std::span<const int>(cycling),
    };
    for (const Sampling& s : settings) {
        CAPTURE(s.temperature);
        CAPTURE(s.min_p);
        CAPTURE(s.top_k);
        CAPTURE(s.top_p);
        for (const std::int32_t budget : {1, 2, 5, 13, 50}) {
            CAPTURE(budget);
            for (const std::int64_t start : {std::int64_t{0}, std::int64_t{7}}) {
                CAPTURE(start);
                for (const std::vector<int32_t>& stops : {std::vector<int32_t>{}, std::vector<int32_t>{0, 5, 11}}) {
                    CAPTURE(stops.size());
                    bool oracle_stop = false;
                    const std::vector<int32_t> expected = oracle_sequence(start, s, vocab, budget, stops, oracle_stop);
                    for (const auto plan : k_plans) {
                        CAPTURE(plan.size());
                        bool stop_hit = false;
                        const std::vector<int32_t> got =
                            dspark_sequence(start, s, vocab, budget, stops, plan, true, stop_hit);
                        CHECK(got == expected);
                        CHECK(stop_hit == oracle_stop);
                        if (stop_hit) {
                            REQUIRE_FALSE(got.empty());
                            CHECK(std::find(stops.begin(), stops.end(), got.back()) != stops.end());
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("host_dspark_verify: explicit window split equals sequential single-row calls") {
    constexpr std::size_t vocab = 24;
    const Sampling s{.temperature = 0.8f, .top_p = 0.92f, .top_k = 10, .seed = 99, .min_p = 0.05f};
    const std::vector<int32_t> stops{};
    // One k = 5 full-match window emits positions 30..35; each equals k = 0 at that position.
    {
        std::vector<int32_t> tokens;
        for (int i = 0; i <= 5; ++i) {
            tokens.push_back(oracle_token_at(30 + i, s, vocab));
        }
        Window w = build_window(30, s, vocab, 5, 0, tokens);
        const VerifyOutcome o = run_window(w, 30, s, vocab, 10, stops);
        CHECK(o.emitted_tokens == tokens);
        CHECK(o.accepted_inputs == 6);
        CHECK(o.accepted_drafts == 5);
        for (int i = 0; i <= 5; ++i) {
            Window one;
            one.logits = position_logits(30 + i, vocab);
            one.drafts = {};
            one.masks = {position_mask(30 + i, vocab)};
            one.mask_spans = {std::span<const std::uint64_t>(one.masks[0])};
            const VerifyOutcome single = run_window(one, 30 + i, s, vocab, 10, stops);
            CHECK(single.emitted_tokens == std::vector<int32_t>{tokens[static_cast<std::size_t>(i)]});
            CHECK(single.accepted_inputs == 1);
            CHECK(single.accepted_drafts == 0);
        }
    }
    // Rejected suffix consumes zero RNG: a window whose draft 0 mismatches emits exactly the k = 0 token even with
    // NaN-poisoned suffix rows, and the following window at pos + 1 matches the next k = 0 token.
    {
        std::vector<int32_t> tokens;
        for (int i = 0; i <= 5; ++i) {
            tokens.push_back(oracle_token_at(30 + i, s, vocab));
        }
        Window w = build_window(30, s, vocab, 5, 2, tokens);
        for (int row = 1; row <= 5; ++row) {
            for (std::size_t v = 0; v < vocab; ++v) {
                w.logits[static_cast<std::size_t>(row) * vocab + v] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        const VerifyOutcome o = run_window(w, 30, s, vocab, 10, stops);
        CHECK(o.emitted_tokens == std::vector<int32_t>{tokens[0]});
        CHECK(o.accepted_inputs == 1);
        CHECK(o.accepted_drafts == 0);
    }
}

TEST_CASE("host_dspark_verify: counter key matches the independent splitmix64 domain values") {
    const std::vector<float> flat(64, 0.0f);
    const Sampling s{.temperature = 1.0f, .seed = 1};
    // Independent Python splitmix64 values: sample_target_row must use kTargetSamplingDomain.
    CHECK(sample_target_row(flat, s, 0) == oracle_sample(flat, s, 0, {}));
    CHECK(sample_target_row(flat, s, 0) == sample_logits(flat, s, 0, {}, {}, kTargetSamplingDomain));
    CHECK(sample_key(1, 0, kTargetSamplingDomain) == 0x43052E0D7891D705ULL);
    int differs_legacy = 0;
    int differs_draft = 0;
    for (std::int64_t p = 0; p < 64; ++p) {
        const std::int32_t target = sample_target_row(flat, s, p);
        CHECK(target == oracle_sample(flat, s, p, {}));
        differs_legacy += target != sample_logits(flat, s, p);
        differs_draft += target != sample_logits(flat, s, p, {}, {}, amiom::dense::kDraftSamplingDomain);
    }
    CHECK(differs_legacy > 0);
    CHECK(differs_draft > 0);
    // Masked row derivation matches the independent oracle too.
    std::vector<std::uint64_t> mask(1, 0ULL);
    for (std::size_t id = 0; id < 64; id += 3) {
        set_bit(mask, id);
    }
    for (std::int64_t p = 0; p < 32; ++p) {
        const auto got = sample_target_row(flat, s, p, mask);
        CHECK(got == oracle_sample(flat, s, p, mask));
        CHECK(sample_logits(flat, s, p, mask, {}, kTargetSamplingDomain) == got);
    }
}

TEST_CASE("host_dspark_verify: full-vocabulary spot check parity") {
    constexpr std::size_t vocab = 129'280;
    const Sampling greedy{.temperature = 0.0f, .seed = 3};
    const Sampling stochastic{.temperature = 0.8f, .top_p = 0.95f, .top_k = 40, .seed = 4, .min_p = 0.02f};
    for (const Sampling& s : {greedy, stochastic}) {
        CAPTURE(s.temperature);
        std::vector<int32_t> tokens;
        tokens.reserve(3);
        for (int i = 0; i < 3; ++i) {
            const std::vector<float> row = position_logits(50 + i, vocab);
            const std::vector<std::uint64_t> mask = position_mask(50 + i, vocab);
            tokens.push_back(oracle_sample(row, s, 50 + i, mask));
        }
        Window w = build_window(50, s, vocab, 2, 0, tokens);
        const VerifyOutcome o = run_window(w, 50, s, vocab, 10, {});
        CHECK(o.emitted_tokens == tokens);
        CHECK(o.accepted_inputs == 3);
        CHECK(o.accepted_drafts == 2);
    }
}

TEST_CASE("host_dspark_verify: multi-sample target distribution under adversarial and biased drafts") {
    const auto heavy_tail = [](std::size_t n) {
        std::vector<float> v(n);
        for (std::size_t i = 0; i < n; ++i) {
            v[i] = 4.0f - 1.5f * std::log(1.0f + static_cast<float>(i));
        }
        return v;
    };
    const auto multimodal = [](std::size_t n) {
        std::vector<float> v(n);
        for (std::size_t i = 0; i < n; ++i) {
            const float x = static_cast<float>(i);
            const float a = 3.0f - 0.55f * std::fabs(x - 4.0f);
            const float b = 2.8f - 0.45f * std::fabs(x - 19.0f);
            const float c = 2.4f - 0.70f * std::fabs(x - 33.0f);
            v[i] = std::max({a, b, c});
        }
        return v;
    };
    struct Case {
        std::vector<float> logits;
        std::vector<std::uint64_t> mask;
        Sampling s;
    };
    std::vector<Case> cases;
    cases.push_back(
        {heavy_tail(32), {}, Sampling{.temperature = 0.9f, .top_p = 0.9f, .top_k = 12, .seed = 101, .min_p = 0.05f}});
    cases.push_back(
        {heavy_tail(32),
         mask_excluding(32, {0, 13, 20}),
         Sampling{.temperature = 1.0f, .top_p = 0.95f, .top_k = 8, .seed = 102, .min_p = 0.1f}});
    cases.push_back(
        {multimodal(48), {}, Sampling{.temperature = 0.8f, .top_p = 0.9f, .top_k = 16, .seed = 103, .min_p = 0.05f}});
    cases.push_back(
        {multimodal(48), {}, Sampling{.temperature = 1.1f, .top_p = 0.95f, .top_k = 0, .seed = 104, .min_p = 0.02f}});
    cases.push_back(
        {multimodal(64),
         mask_excluding(64, {4, 19}),
         Sampling{.temperature = 0.75f, .top_p = 0.85f, .top_k = 10, .seed = 105, .min_p = 0.1f}});

    constexpr std::int64_t kDraws = 40'000;
    for (std::size_t c = 0; c < cases.size(); ++c) {
        CAPTURE(c);
        const std::vector<double> prob = oracle_distribution(cases[c].logits, cases[c].s, cases[c].mask);
        std::int64_t total = 0;
        const std::vector<std::int64_t> counts =
            collect_draws(cases[c].logits, cases[c].mask, cases[c].s, kDraws, total);
        CHECK(total >= kDraws);
        CHECK(total == std::accumulate(counts.begin(), counts.end(), std::int64_t{0}));
        std::size_t support = 0;
        for (std::size_t i = 0; i < prob.size(); ++i) {
            if (prob[i] == 0.0) {
                REQUIRE_MESSAGE(counts[i] == 0, "id ", i, " drawn outside the filtered support");
            } else {
                ++support;
            }
        }
        const double tvd = total_variation(counts, prob, total);
        const ChiSquareResult cs = chi_square_counts(counts, prob, total);
        std::clog << "dspark_verify distribution case " << c << ": draws " << total << ", support " << support
                  << ", chi-square " << cs.statistic << ", df " << cs.df << ", p " << cs.p << ", TVD " << tvd << "\n";
        CHECK(support >= 2);
        CHECK(cs.df >= 1);
        CHECK_MESSAGE(cs.p >= 0.01, "case ", c, ": chi-square p ", cs.p);
        CHECK_MESSAGE(tvd <= 0.015, "case ", c, ": TVD ", tvd);
    }
}
