// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <compare>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace amiom::prompt_cache {

// Reserved bit-31 visual-span key space: text token IDs live in [0, vocab_size) with bit 31 clear,
// while visual-span keys set bit 31 so mixed sequences pass through Chain and Store without collisions.
inline constexpr std::uint32_t kVisualSpanBit = 0x80000000u;
inline constexpr std::int32_t kMaxTextTokenId = 0x7fffffff;

constexpr bool is_visual_span_key(std::int32_t id) noexcept {
    return (static_cast<std::uint32_t>(id) & kVisualSpanBit) != 0u;
}

constexpr std::int32_t make_visual_span_key(std::uint32_t span_hash) noexcept {
    return static_cast<std::int32_t>(span_hash | kVisualSpanBit);
}

constexpr std::uint32_t visual_span_payload(std::int32_t id) noexcept {
    return static_cast<std::uint32_t>(id) & ~kVisualSpanBit;
}

bool validate_text_token(std::int32_t id, std::int32_t vocab_size = kMaxTextTokenId) noexcept;

// An H128 digest: XXH3-128, seed 0.
struct Key {
    std::uint64_t lo = 0, hi = 0;  // XXH128_hash_t's low64, high64
    // The canonical digest as 32 lowercase hex digits: hi, then lo.
    std::string hex() const;
    auto operator<=>(const Key&) const = default;
};

struct KeyHash {
    std::size_t operator()(const Key& k) const noexcept {
        return static_cast<std::size_t>(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull));
    }
};

// What makes KV of one model and format comparable: a different namespace never shares an object.
struct NamespaceInputs {
    std::vector<std::pair<std::string, std::string>> files;  // (name, checksum hex), any order
    std::string host_form;
    std::uint32_t kv_format = 0;
    std::int32_t block_tokens = 512;
    std::string salt;
};
Key namespace_key(const NamespaceInputs&);

// The hash of one chain step: H128(canonical(prev) ‖ ids as i32 LE). A test seam; null is XXH3-128.
using Hasher = Key (*)(Key prev, std::span<const std::int32_t> ids);

// The position hashes of one token sequence: at(0) is the namespace; an even r hashes at(r − 2) with
// two tokens, an odd r hashes at(r − 1) with one. Only the even keys are kept.
class Chain {
public:
    Chain(Key ns, std::span<const std::int32_t> tokens, Hasher = nullptr);
    void append(std::span<const std::int32_t> tokens);  // decoded tokens
    Key ns() const { return even_.front(); }
    std::span<const std::int32_t> tokens() const { return tokens_; }
    std::int32_t size() const { return static_cast<std::int32_t>(tokens_.size()); }
    Key at(std::int32_t r) const;  // r in [0, size()], else std::out_of_range
    Hasher hasher() const { return hasher_; }

private:
    Hasher hasher_;
    std::vector<std::int32_t> tokens_;
    std::vector<Key> even_;  // even_[i] = at(2i)
};

}  // namespace amiom::prompt_cache
