// SPDX-License-Identifier: Apache-2.0

// build/amiom-server, the OpenAI-compatible server: the command line, the config and the exit codes
// (0 normal end, 1 a fatal error, 2 bad_config); its log is JSONL on stdout.

#include <csignal>
#include <exception>
#include <iostream>
#include <optional>
#include <string>

#include "amiom/amiom.hpp"
#include "server/command_line.hpp"
#include "server/config.hpp"
#include "server/log.hpp"
#include "server/run.hpp"

namespace {

using amiom::server::Level;
using amiom::server::Log;

void print_help() {
    std::cout << "Usage: amiom-server [--config FILE] [--set KEY=VALUE]... [--print-config] [--version] [--help]\n"
                 "\n"
                 "The OpenAI-compatible server over the amiom engine; its log is JSON lines on stdout.\n"
                 "\n"
                 "  --config FILE      a JSON object of config keys (prefixes as nested objects)\n"
                 "  --set KEY=VALUE    one config key; VALUE is JSON, else a string; applied in order\n"
                 "  --print-config     write the config line to stdout and exit\n"
                 "  --version          the version and build commit\n"
                 "  --help             this text\n"
                 "\n"
                 "Config keys: amiom-server --print-config.\n";
}

void print_version() {
    const amiom::BuildInfo b = amiom::build_info();
    std::cout << "amiom-server " << b.version << " " << b.git_commit << (b.git_dirty ? " dirty" : "") << "\n";
}

Level log_level(const std::string& name) {
    if (name == "warning") {
        return Level::warning;
    }
    return name == "debug" ? Level::debug : Level::info;
}

int run(int argc, char** argv, Log& fatal) {
    amiom::server::CommandLine command_line;
    try {
        command_line = amiom::server::parse_command_line(argc, argv);
    } catch (const amiom::server::CommandLineError& e) {
        fatal.error("bad_config", e.what());
        return 2;
    }
    if (command_line.help) {
        print_help();
        return 0;
    }
    if (command_line.version) {
        print_version();
        return 0;
    }
    std::optional<amiom::server::Config> config;
    try {
        config.emplace(amiom::server::build_config(command_line));
    } catch (const amiom::server::ConfigError& e) {
        if (e.key().empty()) {
            fatal.error("bad_config", std::string("--config: ") + e.what());
        } else {
            fatal.error("bad_config", e.what(), {{"key", e.key()}});
        }
        return 2;
    }
    Log log(std::cout, log_level(config->get_string("log.level")));
    log.always(config->config_event());
    if (command_line.print_config) {
        return 0;
    }
    return amiom::server::run(*config, log);
}

}  // namespace

int main(int argc, char** argv) {
    // Before any thread starts: socket and pipe writes then fail with EPIPE instead of ending the process.
    std::signal(SIGPIPE, SIG_IGN);  // NOLINT(cert-err33-c): cannot fail for SIGPIPE
    Log fatal(std::cout, Level::warning);
    try {
        return run(argc, argv, fatal);
    } catch (const std::exception& e) {
        fatal.error("startup_failed", e.what());
        return 1;
    } catch (...) {
        fatal.error("startup_failed", "an unknown exception");
        return 1;
    }
}
