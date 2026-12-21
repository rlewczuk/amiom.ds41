// SPDX-License-Identifier: Apache-2.0

// Device-path Prompt Cache transfer of one Session's KV (kv_format 2 or 1): 1x TP-deduplicated capture of Cache Blocks
// and compact Restore Points from rank 0, and broadcast restore to every rank. KvTransfer is the seam DevicePromptCache
// talks to; KvIo is its device adapter. The copy planners below are pure host code (no GPU).

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "amiom/device.hpp"
#include "amiom/engram/streamer.hpp"
#include "amiom/model/kv_cache.hpp"
#include "amiom/prompt_cache/compact_codec.hpp"
#include "amiom/prompt_cache/store.hpp"
#include "amiom/tensor.hpp"

namespace amiom::model {

class KvTransfer {
public:
    virtual ~KvTransfer() = default;

    [[nodiscard]] virtual const prompt_cache::CompactFormatSpec& format() const = 0;
    [[nodiscard]] virtual std::int64_t session_position(int session) const = 0;

    // out_buf's size must be the exact payload size (plan_canonical_block / restore_point_bytes). false: not captured.
    virtual bool capture_block(int session, std::int64_t block_end, prompt_cache::Buffer& out_buf) = 0;
    virtual bool capture_restore_point(
        int session,
        std::int64_t pos,
        const engram::SessionHasherState& engram_state,
        const Tensor* dspark_taps_dev,
        prompt_cache::Buffer& out_buf) = 0;

    // false: the payload does not decode or does not fit; the Session's KV is then undefined (restore nothing on it).
    virtual bool restore_block(int session, std::int64_t block_end, std::span<const std::byte> payload) = 0;
    virtual bool restore_point(
        int session,
        std::int64_t pos,
        std::span<const std::byte> payload,
        engram::SessionHasherState& engram_out,
        Tensor* dspark_taps_dev_out) = 0;
};

// The KvCache format of a layout: kv_format, the 4 KV sources {ratio-2..., ratio-1} in layer order, all n_layers SWA
// layers, 127 window rows and the DSpark tap bytes. Throws unless the table has exactly 4 KV sources.
[[nodiscard]] prompt_cache::CompactFormatSpec compact_spec_for(
    const RestorePointLayout& layout, const LayerTable& table);

enum class KvPool : std::uint8_t { swa, compressed_kv, index_k, compressor_state };
enum class KvSection : std::uint8_t { block, swa, carry, tail };

// One contiguous copy between a KvCache pool view and a payload section. index: the layer (swa), the KV group
// (compressed_kv) or the KV source layer (index_k, compressor_state), as the KvCache accessors take them.
struct KvCopy {
    KvPool pool = KvPool::swa;
    int index = 0;
    std::size_t device_offset = 0;  // bytes into the pool view
    KvSection section = KvSection::block;
    std::size_t section_offset = 0;  // bytes into the payload section
    std::size_t bytes = 0;
    bool operator==(const KvCopy&) const = default;
};

// The copies of one Session's Cache Block [block_end − block_tokens, block_end): KV then Index K rows per source, in
// plan_canonical_block's order. The same on every rank (the pools are replicated).
[[nodiscard]] std::vector<KvCopy> plan_block_copies(
    const prompt_cache::CompactFormatSpec& spec, const LayerTable& table, int session, std::int64_t block_end);

// The copies of one Session's Restore Point at R: the SWA rows of positions [R − 127, R) of every layer in position
// order (positions below 0 are left out), the ratio-2 carry slot at odd R, and the tail rows [⌊R/512⌋·512, R).
[[nodiscard]] std::vector<KvCopy> plan_point_copies(
    const prompt_cache::CompactFormatSpec& spec, const LayerTable& table, int session, std::int64_t R);

// The bytes the copies of one section cover (sum of KvCopy::bytes).
[[nodiscard]] std::size_t section_bytes(std::span<const KvCopy> copies, KvSection section);

class KvIo final : public KvTransfer {
public:
    // devices[r] is rank r's Device (as the KvCache's). Preallocates pinned staging and Events; no device memory.
    KvIo(KvCache& kv, std::vector<Device*> devices);
    ~KvIo() override;
    KvIo(const KvIo&) = delete;
    KvIo& operator=(const KvIo&) = delete;

    [[nodiscard]] const prompt_cache::CompactFormatSpec& format() const override;
    [[nodiscard]] std::int64_t session_position(int session) const override;

    // Reads rank 0 on its transfer_stream() after its compute_stream()'s queued work; returns once the bytes are in
    // out_buf.
    bool capture_block(int session, std::int64_t block_end, prompt_cache::Buffer& out_buf) override;
    bool capture_restore_point(
        int session,
        std::int64_t pos,
        const engram::SessionHasherState& engram_state,
        const Tensor* dspark_taps_dev,
        prompt_cache::Buffer& out_buf) override;

    // Writes every rank on its transfer_stream() and makes its compute_stream() wait for the copies (Event).
    bool restore_block(int session, std::int64_t block_end, std::span<const std::byte> payload) override;
    // Also resets the ratio-2 carry at even R and calls KvCache::on_restored(session, R, true).
    bool restore_point(
        int session,
        std::int64_t pos,
        std::span<const std::byte> payload,
        engram::SessionHasherState& engram_out,
        Tensor* dspark_taps_dev_out) override;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace amiom::model
