// SPDX-License-Identifier: Apache-2.0

// parse_config() and to_json() against the Config table of 002-ENGINE/POLICY/spec.md.

#include <doctest/doctest.h>

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

#include "amiom/placement/config.hpp"

using amiom::placement::Config;
using amiom::placement::parse_config;
using nlohmann::json;

namespace {

// A config with every key of the table away from its default.
json full_override() {
    return json::parse(R"({
        "policy": "static",
        "strata": {"heat_scale": 1000, "decay": 0.5, "decay_tokens": 64, "margin": 1.5, "bonus": 2.5,
                   "max_inflight": 3},
        "tiered": {"host_margin": 1.5, "host_bonus": 0.5, "tail_keep": 2, "reserve_gain": 2.5, "reserve_max": 0.05,
                   "swap_io_budget": 1048576, "swap_backlog_records": 3},
        "hysteresis": {"hysteresis": 2.5, "min_gain": 5.5, "loaned_hysteresis": 1.5, "loaned_min_gain": 2.5,
                       "decay": 0.8, "decay_tokens": 128, "recency_protect_tokens": 32,
                       "short_prompt_bypass_tokens": 24, "strict_demotion": false, "exclusive_gc": false,
                       "lossless_only": false, "d2h_demote_unique_victim": false},
        "route_prior": true,
        "route_tail_skip": true,
        "profile": {"shipped": "/m/shipped", "learned": "/m/learned", "read_only": true, "shipped_only": true},
        "trace": "/tmp/run.trace"
    })");
}

// The message of the std::invalid_argument that parse_config(j) throws.
std::string error_of(const json& j) {
    try {
        (void)parse_config(j);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "(no exception)";
}

}  // namespace

TEST_SUITE("config") {
    TEST_CASE("an empty placement object gives the table's defaults") {
        const Config c = parse_config(json::object());
        CHECK(c.policy == "hysteresis");
        CHECK(c.strata.heat_scale == 512.0);
        CHECK(c.strata.decay == 0.9f);
        CHECK(c.strata.decay_tokens == 256);
        CHECK(c.strata.margin == 1.25f);
        CHECK(c.strata.bonus == 1.0f);
        CHECK(c.strata.max_inflight == 32);   // PERF/POLICY-TUNE; Strata's 8
        CHECK(c.tiered.host_margin == 1.0f);  // POLICY-TIERED's spec.md § Keys
        CHECK(c.tiered.host_bonus == 1.0f);
        CHECK(c.tiered.tail_keep == 1);
        CHECK(c.tiered.reserve_gain == 1.5);
        CHECK(c.tiered.reserve_max == 0.02);
        CHECK(c.tiered.swap_io_budget == 4'194'304);
        CHECK(c.tiered.swap_backlog_records == 2);
        CHECK(c.hysteresis.hysteresis == 2.2f);
        CHECK(c.hysteresis.min_gain == 4.5f);
        CHECK(c.hysteresis.loaned_hysteresis == 1.35f);
        CHECK(c.hysteresis.loaned_min_gain == 1.5f);
        CHECK(c.hysteresis.decay == 0.9f);
        CHECK(c.hysteresis.decay_tokens == 256);
        CHECK(c.hysteresis.recency_protect_tokens == 64);
        CHECK(c.hysteresis.short_prompt_bypass_tokens == 48);
        CHECK(c.hysteresis.strict_demotion);
        CHECK(c.hysteresis.exclusive_gc);
        CHECK(c.hysteresis.lossless_only);
        CHECK(c.hysteresis.d2h_demote_unique_victim);
        CHECK_FALSE(c.route_prior);
        CHECK_FALSE(c.route_tail_skip);
        CHECK(c.profile.shipped.empty());
        CHECK(c.profile.learned.empty());
        CHECK_FALSE(c.profile.read_only);
        CHECK_FALSE(c.profile.shipped_only);
        CHECK(c.trace.empty());
    }

    TEST_CASE("every key of the table can be set") {
        const Config c = parse_config(full_override());
        CHECK(c.policy == "static");
        CHECK(c.strata.heat_scale == 1000.0);
        CHECK(c.strata.decay == 0.5f);
        CHECK(c.strata.decay_tokens == 64);
        CHECK(c.strata.margin == 1.5f);
        CHECK(c.strata.bonus == 2.5f);
        CHECK(c.strata.max_inflight == 3);
        CHECK(c.tiered.host_margin == 1.5f);
        CHECK(c.tiered.host_bonus == 0.5f);
        CHECK(c.tiered.tail_keep == 2);
        CHECK(c.tiered.reserve_gain == 2.5);
        CHECK(c.tiered.reserve_max == 0.05);
        CHECK(c.tiered.swap_io_budget == 1'048'576);
        CHECK(c.tiered.swap_backlog_records == 3);
        CHECK(c.hysteresis.hysteresis == 2.5f);
        CHECK(c.hysteresis.min_gain == 5.5f);
        CHECK(c.hysteresis.loaned_hysteresis == 1.5f);
        CHECK(c.hysteresis.loaned_min_gain == 2.5f);
        CHECK(c.hysteresis.decay == 0.8f);
        CHECK(c.hysteresis.decay_tokens == 128);
        CHECK(c.hysteresis.recency_protect_tokens == 32);
        CHECK(c.hysteresis.short_prompt_bypass_tokens == 24);
        CHECK_FALSE(c.hysteresis.strict_demotion);
        CHECK_FALSE(c.hysteresis.exclusive_gc);
        CHECK_FALSE(c.hysteresis.lossless_only);
        CHECK_FALSE(c.hysteresis.d2h_demote_unique_victim);
        CHECK(c.route_prior);
        CHECK(c.route_tail_skip);
        CHECK(c.profile.shipped == "/m/shipped");
        CHECK(c.profile.learned == "/m/learned");
        CHECK(c.profile.read_only);
        CHECK(c.profile.shipped_only);
        CHECK(c.trace == "/tmp/run.trace");
    }

    TEST_CASE("an unknown key throws, naming the key") {
        CHECK(error_of(json{{"polcy", "strata"}}).find("placement.polcy") != std::string::npos);
        CHECK(error_of(json{{"strata", {{"heat", 1}}}}).find("placement.strata.heat") != std::string::npos);
        CHECK(error_of(json{{"profile", {{"ro", true}}}}).find("placement.profile.ro") != std::string::npos);
        CHECK(error_of(json{{"tiered", {{"margin", 1}}}}).find("placement.tiered.margin") != std::string::npos);
    }

    TEST_CASE("a value outside the table's range throws, naming the key") {
        const auto rejects = [](const json& j, const std::string& key) {
            CAPTURE(j.dump());
            CHECK(error_of(j).find(key) != std::string::npos);
        };
        rejects(json{{"policy", "bogus"}}, "placement.policy");
        rejects(json{{"strata", {{"heat_scale", 0}}}}, "placement.strata.heat_scale");
        rejects(json{{"strata", {{"heat_scale", -1.0}}}}, "placement.strata.heat_scale");
        rejects(json{{"strata", {{"decay", 0}}}}, "placement.strata.decay");
        rejects(json{{"strata", {{"decay", 1.01}}}}, "placement.strata.decay");
        rejects(json{{"strata", {{"decay_tokens", 0}}}}, "placement.strata.decay_tokens");
        rejects(json{{"strata", {{"decay_tokens", 2.5}}}}, "placement.strata.decay_tokens");
        rejects(json{{"strata", {{"margin", 0}}}}, "placement.strata.margin");
        rejects(json{{"strata", {{"bonus", -0.5}}}}, "placement.strata.bonus");
        rejects(json{{"strata", {{"max_inflight", 0}}}}, "placement.strata.max_inflight");
        rejects(json{{"strata", {{"max_inflight", -3}}}}, "placement.strata.max_inflight");
        rejects(json{{"tiered", {{"host_margin", 0.99}}}}, "placement.tiered.host_margin");
        rejects(json{{"tiered", {{"host_bonus", -0.1}}}}, "placement.tiered.host_bonus");
        rejects(json{{"tiered", {{"tail_keep", 3}}}}, "placement.tiered.tail_keep");
        rejects(json{{"tiered", {{"tail_keep", -1}}}}, "placement.tiered.tail_keep");
        rejects(json{{"tiered", {{"tail_keep", 1.5}}}}, "placement.tiered.tail_keep");
        rejects(json{{"tiered", {{"reserve_gain", 0}}}}, "placement.tiered.reserve_gain");
        rejects(json{{"tiered", {{"reserve_max", -0.01}}}}, "placement.tiered.reserve_max");
        rejects(json{{"tiered", {{"reserve_max", 1.01}}}}, "placement.tiered.reserve_max");
        rejects(json{{"tiered", {{"swap_io_budget", -1}}}}, "placement.tiered.swap_io_budget");
        rejects(json{{"tiered", {{"swap_io_budget", 0.5}}}}, "placement.tiered.swap_io_budget");
        rejects(json{{"tiered", {{"swap_backlog_records", -1}}}}, "placement.tiered.swap_backlog_records");
        rejects(json{{"tiered", 1}}, "placement.tiered");
        rejects(json{{"hysteresis", {{"hysteresis", 0.99}}}}, "placement.hysteresis.hysteresis");
        rejects(json{{"hysteresis", {{"min_gain", -0.1}}}}, "placement.hysteresis.min_gain");
        rejects(json{{"hysteresis", {{"loaned_hysteresis", 0.99}}}}, "placement.hysteresis.loaned_hysteresis");
        rejects(json{{"hysteresis", {{"loaned_min_gain", -0.1}}}}, "placement.hysteresis.loaned_min_gain");
        rejects(json{{"hysteresis", {{"decay", 0}}}}, "placement.hysteresis.decay");
        rejects(json{{"hysteresis", {{"decay", 1.01}}}}, "placement.hysteresis.decay");
        rejects(json{{"hysteresis", {{"decay_tokens", 0}}}}, "placement.hysteresis.decay_tokens");
        rejects(json{{"hysteresis", {{"decay_tokens", 2.5}}}}, "placement.hysteresis.decay_tokens");
        rejects(json{{"hysteresis", {{"recency_protect_tokens", -1}}}}, "placement.hysteresis.recency_protect_tokens");
        rejects(
            json{{"hysteresis", {{"short_prompt_bypass_tokens", -1}}}},
            "placement.hysteresis.short_prompt_bypass_tokens");
        rejects(json{{"hysteresis", {{"strict_demotion", 1}}}}, "placement.hysteresis.strict_demotion");
        rejects(json{{"hysteresis", {{"exclusive_gc", "yes"}}}}, "placement.hysteresis.exclusive_gc");
        rejects(json{{"hysteresis", {{"speed", 1}}}}, "placement.hysteresis.speed");
        rejects(json{{"hysteresis", 1}}, "placement.hysteresis");
        rejects(json{{"route_prior", 1}}, "placement.route_prior");
        rejects(json{{"route_tail_skip", "on"}}, "placement.route_tail_skip");
        // lossless_only rejects lossy routing, naming the offending key; false permits it.
        rejects(json{{"route_prior", true}}, "placement.route_prior");
        rejects(json{{"route_tail_skip", true}}, "placement.route_tail_skip");
        rejects(json{{"route_prior", true}, {"hysteresis", {{"lossless_only", true}}}}, "placement.route_prior");
    }

    TEST_CASE("lossless_only false permits route_prior and route_tail_skip") {
        const Config c = parse_config(
            json{{"route_prior", true}, {"route_tail_skip", true}, {"hysteresis", {{"lossless_only", false}}}});
        CHECK(c.route_prior);
        CHECK(c.route_tail_skip);
        CHECK_FALSE(c.hysteresis.lossless_only);
    }

    TEST_CASE("policy names hysteresis, colibri and lru are accepted") {
        for (const char* name : {"hysteresis", "colibri", "lru"}) {
            CAPTURE(name);
            CHECK(parse_config(json{{"policy", name}}).policy == name);
        }
    }

    TEST_CASE("the edges of the table's ranges are accepted") {
        const Config c =
            parse_config(json{{"strata", {{"decay", 1}, {"decay_tokens", 1}, {"bonus", 0}, {"max_inflight", 1}}}});
        CHECK(c.strata.decay == 1.0f);
        CHECK(c.strata.decay_tokens == 1);
        CHECK(c.strata.bonus == 0.0f);
        CHECK(c.strata.max_inflight == 1);
        const Config t = parse_config(
            json{
                {"policy", "tiered"},
                {"tiered",
                 {{"host_margin", 1},
                  {"host_bonus", 0},
                  {"tail_keep", 0},
                  {"reserve_max", 0},
                  {"swap_io_budget", 0},
                  {"swap_backlog_records", 0}}},
                {"hysteresis",
                 {{"hysteresis", 1},
                  {"min_gain", 0},
                  {"loaned_hysteresis", 1},
                  {"loaned_min_gain", 0},
                  {"decay", 1},
                  {"decay_tokens", 1},
                  {"recency_protect_tokens", 0},
                  {"short_prompt_bypass_tokens", 0}}}});
        CHECK(t.policy == "tiered");
        CHECK(t.tiered.host_margin == 1.0f);
        CHECK(t.tiered.host_bonus == 0.0f);
        CHECK(t.tiered.tail_keep == 0);
        CHECK(t.tiered.reserve_max == 0.0);
        CHECK(t.tiered.swap_io_budget == 0);
        CHECK(t.tiered.swap_backlog_records == 0);
        CHECK(t.hysteresis.hysteresis == 1.0f);
        CHECK(t.hysteresis.min_gain == 0.0f);
        CHECK(t.hysteresis.loaned_hysteresis == 1.0f);
        CHECK(t.hysteresis.loaned_min_gain == 0.0f);
        CHECK(t.hysteresis.decay == 1.0f);
        CHECK(t.hysteresis.decay_tokens == 1);
        CHECK(t.hysteresis.recency_protect_tokens == 0);
        CHECK(t.hysteresis.short_prompt_bypass_tokens == 0);
        CHECK(parse_config(json{{"tiered", {{"tail_keep", 2}, {"reserve_max", 1}}}}).tiered.tail_keep == 2);
        CHECK(parse_config(json{{"tiered", {{"reserve_gain", 1e-9}}}}).tiered.reserve_gain == 1e-9);
        CHECK(
            parse_config(json{{"tiered", {{"swap_io_budget", 1'000'000'000'000}}}}).tiered.swap_io_budget ==
            1'000'000'000'000);
    }

    TEST_CASE("a value of the wrong JSON type throws, naming the key") {
        CHECK(error_of(json{{"strata", {{"margin", "1.25"}}}}).find("placement.strata.margin") != std::string::npos);
        CHECK(error_of(json{{"profile", {{"read_only", 1}}}}).find("placement.profile.read_only") != std::string::npos);
        CHECK(error_of(json{{"trace", 5}}).find("placement.trace") != std::string::npos);
        CHECK(error_of(json{{"strata", 1}}).find("placement.strata") != std::string::npos);
        CHECK(error_of(json::array()).find("placement") != std::string::npos);
    }

    TEST_CASE("to_json round-trips the defaults and a fully overridden config") {
        const Config defaults;
        CHECK(parse_config(to_json(defaults)) == defaults);
        const Config full = parse_config(full_override());
        CHECK(parse_config(to_json(full)) == full);
        CHECK(to_json(full) == full_override());
    }

    TEST_CASE("to_json writes the float constants as their shortest decimal") {
        CHECK(to_json(Config{})["strata"]["decay"].dump() == "0.9");
        CHECK(to_json(Config{})["strata"]["margin"].dump() == "1.25");
        const json h = to_json(Config{})["hysteresis"];
        CHECK(h["hysteresis"].dump() == "2.2");
        CHECK(h["min_gain"].dump() == "4.5");
        CHECK(h["loaned_hysteresis"].dump() == "1.35");
        CHECK(h["loaned_min_gain"].dump() == "1.5");
        CHECK(h["decay"].dump() == "0.9");
    }

    TEST_CASE("the learned profile defaults to ~/.cache/amiom/<model-stem>.usage-profile.learned") {
        const std::filesystem::path single = learned_profile_path(Config{}, "/models/deepseek-v41.gguf");
        CHECK(single.string().ends_with("/.cache/amiom/deepseek-v41.usage-profile.learned"));
        const std::filesystem::path sharded =
            learned_profile_path(Config{}, "/models/deepseek-v41-00002-of-00008.gguf");
        CHECK(sharded.string().ends_with("/.cache/amiom/deepseek-v41.usage-profile.learned"));
        Config moved;
        moved.profile.learned = "/elsewhere/counts";
        CHECK(learned_profile_path(moved, "/models/deepseek-v41.gguf") == "/elsewhere/counts");
    }
}
