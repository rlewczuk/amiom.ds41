// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <fnmatch.h>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace amiom::perf {

inline constexpr const char* kUsage =
    "usage: opbench [--help|-h] [--list] [--reps N] [glob ...]\n"
    "  glob     fnmatch pattern on bench names, e.g. 'add/*' (none: every bench)\n"
    "  --list   print selected benches (name, reps, bytes/FLOPs) without opening a HIP device\n"
    "  --reps N calls per graph replay for every selected bench (default: each bench's own)\n"
    "  AMIOM_OPBENCH_ARGS: extra arguments, split on whitespace, appended after argv\n";

struct ParsedArgs {
    bool help = false;
    bool list = false;
    std::optional<int> reps;
    std::vector<std::string> globs;
    std::string error;

    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

[[nodiscard]] inline ParsedArgs parse_args(std::span<const std::string> cli_args, std::string_view env_args = {}) {
    std::vector<std::string> args(cli_args.begin(), cli_args.end());
    if (!env_args.empty()) {
        std::istringstream words{std::string(env_args)};
        args.insert(args.end(), std::istream_iterator<std::string>(words), std::istream_iterator<std::string>());
    }

    ParsedArgs out;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--help" || a == "-h") {
            out.help = true;
            return out;
        }
        if (a == "--list") {
            out.list = true;
        } else if (a == "--reps") {
            std::size_t used = 0;
            int n = 0;
            if (i + 1 < args.size()) {
                try {
                    n = std::stoi(args[i + 1], &used);
                } catch (const std::exception&) {
                    used = 0;
                }
            }
            if (i + 1 >= args.size() || used != args[i + 1].size() || n < 1) {
                out.error = "opbench: --reps needs a positive integer";
                return out;
            }
            out.reps = n;
            ++i;
        } else if (a.starts_with("-")) {
            out.error = "opbench: unknown option '" + a + "'";
            return out;
        } else {
            out.globs.push_back(a);
        }
    }
    return out;
}

[[nodiscard]] inline std::optional<std::string> find_duplicate_name(std::span<const std::string> names) {
    std::vector<std::string> sorted(names.begin(), names.end());
    std::sort(sorted.begin(), sorted.end());
    if (const auto dup = std::adjacent_find(sorted.begin(), sorted.end()); dup != sorted.end()) {
        return *dup;
    }
    return std::nullopt;
}

struct SelectionResult {
    std::vector<std::size_t> indices;
    std::string error;

    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

[[nodiscard]] inline SelectionResult select_benches(
    std::span<const std::string> names, std::span<const std::string> globs) {
    SelectionResult result;
    for (const std::string& g : globs) {
        const bool matched = std::any_of(names.begin(), names.end(), [&](const std::string& name) {
            return ::fnmatch(g.c_str(), name.c_str(), 0) == 0;
        });
        if (!matched) {
            result.error = "opbench: '" + g + "' matches no bench (--list shows them)";
            return result;
        }
    }
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (globs.empty() || std::any_of(globs.begin(), globs.end(), [&](const std::string& g) {
                return ::fnmatch(g.c_str(), names[i].c_str(), 0) == 0;
            })) {
            result.indices.push_back(i);
        }
    }
    return result;
}

struct TimingSummary {
    double median_us = 0.0;
    double min_us = 0.0;
    double gb_per_s = 0.0;
    double tflops = 0.0;
};

[[nodiscard]] inline TimingSummary summarize_samples(std::vector<double> samples_us, double bytes, double flops) {
    if (samples_us.empty()) {
        throw std::invalid_argument("summarize_samples requires at least one sample");
    }
    std::sort(samples_us.begin(), samples_us.end());
    TimingSummary out;
    out.min_us = samples_us.front();
    out.median_us = samples_us[samples_us.size() / 2];
    if (bytes > 0.0 && out.median_us > 0.0) {
        out.gb_per_s = bytes / (out.median_us * 1e3);
    }
    if (flops > 0.0 && out.median_us > 0.0) {
        out.tflops = flops / (out.median_us * 1e6);
    }
    return out;
}

[[nodiscard]] inline std::string format_machine_state(
    std::string_view loadavg_text, std::string_view pressure_io_text) {
    std::string load;
    {
        std::istringstream in{std::string(loadavg_text)};
        in >> load;
    }
    if (load.empty()) {
        load = "n/a";
    }

    std::string io = "n/a";
    std::istringstream pressure{std::string(pressure_io_text)};
    for (std::string line; std::getline(pressure, line);) {
        if (line.starts_with("full")) {
            constexpr std::string_view kKey = "avg60=";
            const auto at = line.find(kKey);
            if (at != std::string::npos) {
                const auto start = at + kKey.size();
                const auto end = line.find(' ', start);
                const auto token = line.substr(start, end == std::string::npos ? std::string::npos : end - start);
                if (!token.empty()) {
                    io = token;
                }
            }
            break;
        }
    }
    return "1-min load " + load + ", io full avg60 " + io;
}

[[nodiscard]] inline std::string read_machine_state() {
    auto read_all = [](const char* path) {
        std::ifstream in(path);
        if (!in) {
            return std::string{};
        }
        std::ostringstream buf;
        buf << in.rdbuf();
        return buf.str();
    };
    return format_machine_state(read_all("/proc/loadavg"), read_all("/proc/pressure/io"));
}

}  // namespace amiom::perf
