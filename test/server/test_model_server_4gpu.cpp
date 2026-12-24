// SPDX-License-Identifier: Apache-2.0

// 4-GPU full-model HTTP & OpenSSL TLS E2E test (model_server_4gpu, LABEL model GPUS 4 LOCKS ram):
// spawns build/amiom-server under a PATH stripped of python/python3 supervising 4x R9700 build/amiom
// (1214 MXFP4 + --engram-file) over HTTP and TLS 1.2+. Strictly HIP-free test binary.

#include <doctest/doctest.h>

#include <signal.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "sse.hpp"
#include "subprocess.hpp"
#include "temp_dir.hpp"
#include "test_client.hpp"
#include "tls_cert.hpp"

namespace {

using namespace std::chrono_literals;
using amiom::test::Subprocess;
using amiom::test::TempDir;
using amiom::test::server::ClientResponse;
using amiom::test::server::make_test_cert;
using amiom::test::server::parse_sse;
using amiom::test::server::slack;
using amiom::test::server::TestCert;
using amiom::test::server::TestClient;
using amiom::test::server::TlsClient;
using nlohmann::json;

std::string env_or_default(const char* name, const char* fallback) {
    if (const char* v = std::getenv(name); v != nullptr && v[0] != '\0') {
        return std::string(v);
    }
    return std::string(fallback);
}

std::string http_req(
    const std::string& method, const std::string& path, const std::string& body = "", const std::string& extra = "") {
    std::string r = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    if (!body.empty() || method == "POST" || method == "PUT") {
        r += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    r += extra + "\r\n" + body;
    return r;
}

ClientResponse send_http(std::uint16_t port, const std::string& req, std::chrono::duration<double> timeout = 180s) {
    TestClient c(port);
    REQUIRE(c.connected());
    REQUIRE(c.send(req));
    return c.read_response(slack(timeout));
}

ClientResponse send_tls(
    std::uint16_t port,
    const std::string& ca_path,
    const std::string& req,
    std::chrono::duration<double> timeout = 180s) {
    TestClient c(port, TlsClient{ca_path});
    REQUIRE_MESSAGE(c.connected(), "TLS connect failed: ", c.tls_error());
    REQUIRE(c.send(req));
    return c.read_response(slack(timeout));
}

std::uint16_t parse_port_from_addr(const std::string& addr) {
    const auto colon = addr.rfind(':');
    REQUIRE(colon != std::string::npos);
    return static_cast<std::uint16_t>(std::stoi(addr.substr(colon + 1)));
}

void require_200(const ClientResponse& r, Subprocess& srv, const char* label) {
    if (r.status == 200) {
        return;
    }
    srv.signal(SIGTERM);
    const auto fin = srv.finish(Subprocess::Clock::now() + std::chrono::seconds(30));
    std::string diag = std::string(label) + " returned status " + std::to_string(r.status) + " body=" + r.body +
                       "\n--- server out (tail) ---\n";
    const std::size_t start = fin.out.size() > 30 ? fin.out.size() - 30 : 0;
    for (std::size_t i = start; i < fin.out.size(); ++i) {
        diag += fin.out[i].text + "\n";
    }
    diag += "--- server err (tail) ---\n";
    const std::size_t estart = fin.err.size() > 20 ? fin.err.size() - 20 : 0;
    for (std::size_t i = estart; i < fin.err.size(); ++i) {
        diag += fin.err[i].text + "\n";
    }
    FAIL(diag);
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("model_server_4gpu: 4x R9700 1214 MXFP4 + engram HTTP & TLS E2E, zero-Python") {
        const std::string model_path = env_or_default(
            "AMIOM_MODEL",
            "/v/data1/amiom/models/deepseek-v4.1-flash-1214-mxfp4/deepseek-v4.1-flash-1214-mxfp4-00001-of-00003.gguf");
        const std::string engram_path = env_or_default(
            "AMIOM_ENGRAM_FILE", "/v/data1/amiom/models/engram/deepseek-v4.1-flash-1214-engram-fp8.gguf");

        REQUIRE_MESSAGE(std::filesystem::exists(model_path), "missing staged 1214 model: ", model_path);
        REQUIRE_MESSAGE(std::filesystem::exists(engram_path), "missing staged engram file: ", engram_path);

        TempDir dir;
        TempDir empty_path_dir;
        const TestCert cert = make_test_cert(dir, "model4gpu");

        const json engine_sets = json::array(
            {"model=" + model_path,
             "engram_file=" + engram_path,
             "device.ids=[0,1,2,3]",
             "context_length=4096",
             "memory.cap_mib=212992",
             "prompt_cache.host.mib=1024",
             "drafter=embedded",
             "prefill.keep_tokens=2560",
             "moe.host_fill=true"});

        const std::vector<std::string> argv{
            AMIOM_SERVER_BIN,
            "--set",
            "listen.http=127.0.0.1:0",
            "--set",
            "listen.https=127.0.0.1:0",
            "--set",
            "tls.cert=" + cert.cert_path,
            "--set",
            "tls.key=" + cert.key_path,
            "--set",
            "log.cache=all",
            "--set",
            "log.engine=all",
            "--set",
            "engine.startup_timeout_s=600",
            "--set",
            "engine.stop_timeout_s=120",
            "--set",
            "engine.command=[\"" + std::string(AMIOM_BIN) + "\"]",
            "--set",
            "engine.set=" + engine_sets.dump()};

        // Strip PATH of python/python3 (empty PATH directory), preserving ROCR_VISIBLE_DEVICES and TMPDIR.
        std::vector<std::string> env{"PATH=" + empty_path_dir.root().string()};
        for (const char* k : {"ROCR_VISIBLE_DEVICES", "TMPDIR", "HOME"}) {
            if (const char* v = std::getenv(k); v != nullptr) {
                env.push_back(std::string(k) + "=" + v);
            }
        }

        Subprocess srv(argv, env);
        const auto startup_deadline = Subprocess::Clock::now() + std::chrono::seconds(600);

        std::uint16_t http_port = 0;
        std::uint16_t https_port = 0;
        bool engine_ready = false;
        bool host_cache_loaded = false;

        while ((!http_port || !https_port || !engine_ready || !host_cache_loaded) &&
               Subprocess::Clock::now() < startup_deadline) {
            auto line = srv.wait_line(
                Subprocess::Stream::out,
                [&](const std::string& l) {
                    if (!host_cache_loaded && l.find("host_cache_loaded") != std::string::npos) {
                        return true;
                    }
                    const json j = json::parse(l, nullptr, false);
                    if (!j.is_object()) {
                        return false;
                    }
                    const std::string type = j.value("type", "");
                    if (type == "listening") {
                        const std::string addr = j.value("address", "");
                        if (j.value("scheme", "") == "https") {
                            return https_port == 0 && !addr.empty();
                        }
                        return http_port == 0 && !addr.empty();
                    }
                    return type == "engine_ready" && !engine_ready;
                },
                startup_deadline);
            REQUIRE_MESSAGE(line.has_value(), "4-GPU amiom-server did not reach ready + host_cache_loaded in time");
            if (!(line)) {
                std::abort();
            }
            if (line->text.find("host_cache_loaded") != std::string::npos) {
                host_cache_loaded = true;
            }
            const json j = json::parse(line->text, nullptr, false);
            if (!j.is_object()) {
                continue;
            }
            const std::string type = j.value("type", "");
            if (type == "listening") {
                const std::string addr = j.value("address", "");
                if (j.value("scheme", "") == "https") {
                    https_port = parse_port_from_addr(addr);
                } else {
                    http_port = parse_port_from_addr(addr);
                }
            } else if (type == "engine_ready") {
                engine_ready = true;
            }
        }
        REQUIRE(http_port != 0);
        REQUIRE(https_port != 0);
        REQUIRE(engine_ready);
        REQUIRE(host_cache_loaded);

        // 1. /health ready over both HTTP and TLS.
        {
            const auto r_http = send_http(http_port, http_req("GET", "/health"));
            REQUIRE(r_http.status == 200);
            const auto r_tls = send_tls(https_port, cert.cert_path, http_req("GET", "/health"));
            REQUIRE(r_tls.status == 200);
        }

        // 2. Streaming /v1/chat/completions with thinking + GBNF-constrained DSML tool call.
        {
            const json req = {
                {"model", "deepseek-v4.1-flash"},
                {"reasoning_effort", "low"},
                {"stream", true},
                {"stream_options", {{"include_usage", true}}},
                {"tools",
                 json::array(
                     {{{"type", "function"},
                       {"function",
                        {{"name", "get_weather"},
                         {"description", "Return the weather for a city."},
                         {"parameters",
                          {{"type", "object"},
                           {"properties", {{"city", {{"type", "string"}}}}},
                           {"required", json::array({"city"})}}}}}}})},
                {"tool_choice", "required"},
                {"messages", {{{"role", "user"}, {"content", "Call get_weather for Tokyo."}}}},
                {"max_tokens", 256},
                {"seed", 42}};
            const auto r = send_http(http_port, http_req("POST", "/v1/chat/completions", req.dump()));
            require_200(r, srv, "chat/completions streaming tool call");
            const auto sse = parse_sse(r.body);
            REQUIRE(sse.problem.empty());
            REQUIRE(!sse.data().empty());
            CHECK(sse.data().back() == "[DONE]");
            bool saw_tool_call = false;
            std::string tool_args;
            for (const std::string& d : sse.data()) {
                if (d == "[DONE]") {
                    break;
                }
                const json c = json::parse(d);
                if (!c.contains("choices") || c["choices"].empty()) {
                    continue;
                }
                const json& delta = c["choices"][0]["delta"];
                if (delta.contains("tool_calls")) {
                    saw_tool_call = true;
                    for (const auto& tc : delta["tool_calls"]) {
                        if (tc.contains("function") && tc["function"].contains("arguments")) {
                            tool_args += tc["function"]["arguments"].get<std::string>();
                        }
                    }
                }
            }
            CHECK(saw_tool_call);
            if (!tool_args.empty()) {
                CHECK(json::accept(tool_args));
            }
        }

        // 3. /v1/responses over TLS.
        {
            const json req = {
                {"model", "deepseek-v4.1-flash"},
                {"input", "Reply with one word: pong."},
                {"reasoning", {{"effort", "none"}}},
                {"max_output_tokens", 32}};
            const auto r = send_tls(https_port, cert.cert_path, http_req("POST", "/v1/responses", req.dump()));
            require_200(r, srv, "responses over TLS");
            const json j = json::parse(r.body);
            CHECK(j.at("object") == "response");
            CHECK(j.at("usage").at("output_tokens").get<int>() >= 1);
        }

        // 4. Multi-turn /v1/ttiom/cache Prompt Cache hit (cached_tokens > 0, zero render_mismatch).
        {
            const std::string cache_hdr = "X-Ttiom-Cache-Entry: model-4gpu-conv\r\n";
            const std::string sys_prompt =
                "You are a concise, deterministic assistant. Always answer with one short sentence.";
            const json t1 = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"ttiom:cache", {{"ttl", "30m"}}},
                {"messages",
                 {{{"role", "system"}, {"content", sys_prompt}},
                  {{"role", "user"}, {"content", "What is 2 + 2? Answer with just 4."}}}},
                {"temperature", 0},
                {"max_tokens", 32},
                {"seed", 7}};
            const auto r1 = send_http(http_port, http_req("POST", "/v1/chat/completions", t1.dump(), cache_hdr));
            require_200(r1, srv, "cache turn 1");
            const json j1 = json::parse(r1.body);
            CHECK(j1.contains("ttiom:cache"));
            const std::string reply1 = j1.at("choices").at(0).at("message").at("content").get<std::string>();

            const json t2 = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"messages",
                 {{{"role", "system"}, {"content", sys_prompt}},
                  {{"role", "user"}, {"content", "What is 2 + 2? Answer with just 4."}},
                  {{"role", "assistant"}, {"content", reply1}},
                  {{"role", "user"}, {"content", "And what is 3 + 3? Answer with just 6."}}}},
                {"temperature", 0},
                {"max_tokens", 32},
                {"seed", 8}};
            const auto r2 = send_http(http_port, http_req("POST", "/v1/chat/completions", t2.dump(), cache_hdr));
            require_200(r2, srv, "cache turn 2");
            const json j2 = json::parse(r2.body);
            const int cached = j2.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>();
            MESSAGE("4-GPU turn 2 cached_tokens = ", cached);
            CHECK(cached > 0);

            const auto c_stats = send_http(http_port, http_req("GET", "/v1/ttiom/cache"));
            REQUIRE(c_stats.status == 200);
            CHECK(json::parse(c_stats.body).at("object") == "ttiom.cache");
        }

        // 5. Clean SIGTERM shutdown -> exit 0, zero render_mismatch.
        srv.signal(SIGTERM);
        const auto fin = srv.finish(Subprocess::Clock::now() + std::chrono::seconds(120));
        CHECK(fin.exit_code == 0);
        for (const auto& l : fin.out) {
            const json j = json::parse(l.text, nullptr, false);
            if (j.is_object()) {
                CHECK_MESSAGE(j.value("type", "") != "render_mismatch", "unexpected render_mismatch: ", l.text);
            }
        }
    }
}
