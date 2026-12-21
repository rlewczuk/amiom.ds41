// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "amiom/placement/policy.hpp"

namespace amiom::placement {

struct ProfileOptions {
    // Never written. Empty: the uniform profile, every (layer, expert) count 1, of layers × experts and k (all three
    // required, > 0, else std::invalid_argument); the learned counts are read, added and saved as over a file.
    std::filesystem::path shipped;
    std::filesystem::path learned;  // the engine's counts; replaced atomically by save()
    bool read_only = false;         // count in memory, never write
    bool shipped_only = false;      // learned counts are neither read nor written
    // The model's dimensions (the Coded Pack's), 0: the shipped file's. The profile uses rows 0…layers−1 and
    // refuses a file with fewer rows or other experts (docs/formats.md § Usage Profile).
    std::uint16_t layers = 0, experts = 0;
    std::uint32_t k = 0;  // used only for the uniform profile; a file's k wins
};

// The Usage Profile (docs/formats.md § Usage Profile): shipped counts plus the
// engine-learned ones, per (Backbone layer, expert). Warnings go to std::cerr.
class UsageProfile {
public:
    // A missing or invalid shipped file (fewer rows or other experts than the options' dimensions) throws
    // std::runtime_error naming the path and the reason. A missing learned file gives zeros; an unreadable or
    // wrong-shaped one gives a warning and zeros, and the next save replaces it.
    static UsageProfile load(const ProfileOptions&);

    std::uint16_t layers() const { return layers_; }
    std::uint16_t experts() const { return experts_; }
    std::uint32_t k() const { return k_; }

    // shipped + learned, or shipped alone with shipped_only; experts() values.
    std::span<const std::uint64_t> counts(std::uint16_t layer) const;

    // Adds 1 per pick to the learned counts (nothing with shipped_only).
    void count(const LayerStep&);

    // The 80/20 refresh (src.ref/project-maya/docs/DS4_PROFILE_REFRESH.md): per layer whose recent total R is > 0,
    // counts become recent[e] + round(hist[e] · (R · (1 − w) / w) / H), H the layer's historical total, rounded half
    // up and saturating at UINT64_MAX: the historical prior normalized to (1 − w) / w of the recent total (1/4 at the
    // default w = 0.8), so recent and prior weigh w : 1 − w and the recent count scale is kept. A layer with H = 0
    // takes the recent counts alone; a layer with R = 0 keeps its historical counts. The blend replaces counts(), and
    // the learned counts become the blend itself, the shipped prior included: save() writes them with source
    // "learned+shipped", and load() takes such a learned file as counts() without adding the shipped counts again,
    // so the blend survives restarts (counts() == learned, else shipped + learned). std::invalid_argument when w is
    // not in (0, 1] or the dimensions differ.
    void refresh_80_20(const UsageProfile& recent, float recent_weight = 0.8f);

    // Writes <learned>.tmp, fsyncs it and renames it over <learned>. Does nothing
    // and returns true with read_only or shipped_only. On failure: a warning,
    // false, and the old file left intact.
    bool save() const;

private:
    UsageProfile() = default;
    ProfileOptions options_;
    std::uint16_t layers_ = 0, experts_ = 0;
    std::uint32_t k_ = 0;
    std::string model_;
    std::vector<std::uint64_t> learned_;   // layer-major
    std::vector<std::uint64_t> combined_;  // what counts() returns: learned_ + (shipped, unless learned_has_shipped_)
    bool learned_has_shipped_ = false;     // learned_ holds the shipped prior too (after refresh_80_20)
    std::uint64_t learned_tokens_ = 0;
};

}  // namespace amiom::placement
