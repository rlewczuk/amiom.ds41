// SPDX-License-Identifier: Apache-2.0

// 1-GPU HTTP & OpenSSL TLS E2E test (device_server_e2e, LABEL device GPUS 1 NEEDS AMIOM_DATA_DIR):
// spawns build/amiom-server supervising real build/amiom (DeviceBackend) on a compact (< 2 MiB)
// synthetic 4-layer DS4.1-geometry GGUF with DeepSeek special tokens. Strictly HIP-free test binary.

#include <doctest/doctest.h>
#include <cstdlib>

#include <openssl/ssl.h>
#include <signal.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "amiom/bf16.hpp"
#include "amiom/loader/gguf.hpp"
#include "gguf_writer.hpp"
#include "sse.hpp"
#include "subprocess.hpp"
#include "temp_dir.hpp"
#include "test_client.hpp"
#include "tls_cert.hpp"
#include "tokenizer/unicode.h"

namespace {

using namespace std::chrono_literals;
using amiom::BFloat16;
using amiom::gguf::Type;
using amiom::test::GgufWriter;
using amiom::test::Subprocess;
using amiom::test::TempDir;
using amiom::test::server::ClientResponse;
using amiom::test::server::Clock;
using amiom::test::server::make_test_cert;
using amiom::test::server::parse_sse;
using amiom::test::server::slack;
using amiom::test::server::TestCert;
using amiom::test::server::TestClient;
using amiom::test::server::TlsClient;
using nlohmann::json;

std::vector<std::byte> make_f32_payload(std::size_t n, float val) {
    std::vector<std::byte> out(n * sizeof(float));
    for (std::size_t i = 0; i < n; ++i) {
        std::memcpy(out.data() + i * sizeof(float), &val, sizeof(float));
    }
    return out;
}

std::vector<std::byte> make_bf16_payload(std::size_t n, float scale, int seed) {
    std::vector<std::byte> out(n * 2u);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t h = static_cast<std::uint32_t>(
            (i * 2654435761ULL) ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed)) * 2246822519ULL));
        const float v = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        const std::uint16_t bits = BFloat16::from_float_rne(v).bits;
        std::memcpy(out.data() + i * 2u, &bits, 2u);
    }
    return out;
}

std::vector<std::byte> make_mxfp4_payload(std::size_t rows, std::size_t cols, std::size_t experts, int seed) {
    const std::size_t blocks_per_row = cols / 32u;
    const std::size_t total_blocks = experts * rows * blocks_per_row;
    std::vector<std::byte> buf(total_blocks * 17u);
    for (std::size_t b = 0; b < total_blocks; ++b) {
        std::byte* p = buf.data() + b * 17u;
        p[0] = static_cast<std::byte>(122u + ((b + static_cast<std::size_t>(seed)) % 3u));
        for (std::size_t i = 0; i < 16u; ++i) {
            const std::uint8_t lo =
                static_cast<std::uint8_t>((b * 7u + i * 3u + static_cast<std::size_t>(seed)) & 0x0Fu);
            const std::uint8_t hi =
                static_cast<std::uint8_t>((b * 11u + i * 5u + static_cast<std::size_t>(seed) + 1u) & 0x0Fu);
            p[1u + i] = static_cast<std::byte>((hi << 4u) | lo);
        }
    }
    return buf;
}

// Writes a compact (< 5 MiB) 4-layer DS4.1-geometry synthetic GGUF with DeepSeek special tokens.
std::filesystem::path write_tiny_ds41_gguf(const std::filesystem::path& path) {
    constexpr std::size_t kVocab = 271;
    constexpr std::size_t kDim = 64;
    constexpr std::size_t kLayers = 4;
    constexpr std::size_t kHeads = 2;
    constexpr std::size_t kHeadDim = 512;
    constexpr std::size_t kQLora = 32;
    constexpr std::size_t kOGroups = 2;
    constexpr std::size_t kOLora = 32;
    constexpr std::size_t kGroupIn = (kHeads / kOGroups) * kHeadDim;
    constexpr std::size_t kIdxHeads = 32;
    constexpr std::size_t kIdxHeadDim = 128;
    constexpr std::size_t kExperts = 4;
    constexpr std::size_t kInter = 64;
    constexpr std::size_t kHcMult = 4;
    constexpr std::size_t kHcMix = kHcMult * (kHcMult + 2u);

    GgufWriter w;
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.vocab_size", static_cast<std::uint32_t>(kVocab));
    w.add_u32("deepseek41.embedding_length", static_cast<std::uint32_t>(kDim));
    w.add_u32("deepseek41.block_count", static_cast<std::uint32_t>(kLayers));
    w.add_u32("deepseek41.attention.head_count", static_cast<std::uint32_t>(kHeads));
    w.add_u32("deepseek41.attention.key_length", static_cast<std::uint32_t>(kHeadDim));
    w.add_u32("deepseek41.attention.q_lora_rank", static_cast<std::uint32_t>(kQLora));
    w.add_u32("deepseek41.attention.output_group_count", static_cast<std::uint32_t>(kOGroups));
    w.add_u32("deepseek41.attention.output_lora_rank", static_cast<std::uint32_t>(kOLora));
    w.add_u32("deepseek41.attention.sliding_window", 128);
    w.add_u32("deepseek41.attention.indexer.head_count", static_cast<std::uint32_t>(kIdxHeads));
    w.add_u32("deepseek41.attention.indexer.key_length", static_cast<std::uint32_t>(kIdxHeadDim));
    const std::array<std::int32_t, 4> ratios{0, 2, 1, 1};
    w.add_array_i32("deepseek41.attention.compress_ratios", ratios);
    const std::array<std::int32_t, 2> kv_sources{1, 2};
    const std::array<std::int32_t, 2> idx_sources{1, 2};
    w.add_array_i32("deepseek41.kv_source_layer_ids", kv_sources);
    w.add_array_i32("deepseek41.index_source_layer_ids", idx_sources);
    w.add_u32("deepseek41.attention.candidate_source_layer_id", 2);
    w.add_u32("deepseek41.expert_count", static_cast<std::uint32_t>(kExperts));
    w.add_u32("deepseek41.expert_used_count", 2);
    w.add_f32("deepseek41.expert_weights_scale", 1.5f);
    w.add_u32("deepseek41.expert_feed_forward_length", static_cast<std::uint32_t>(kInter));
    const std::array<float, 4> clamps{10.0f, 10.0f, 10.0f, 10.0f};
    w.add_array_f32("deepseek41.swiglu_clamp_shexp", clamps);
    w.add_array_i32("deepseek41.engram.layer_ids", {});
    w.add_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
    w.add_f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    w.add_u32("deepseek41.hyper_connection.count", static_cast<std::uint32_t>(kHcMult));
    w.add_u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
    w.add_u32("deepseek41.rope.dimension_count", 64);
    w.add_u32("deepseek41.rope.scaling.original_context_length", 65536);
    w.add_f32("deepseek41.rope.freq_base", 10000.0f);
    w.add_f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
    w.add_f32("deepseek41.rope.scaling.factor", 16.0f);
    w.add_f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0f);
    w.add_f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0f);

    // GPT-2 byte tokenizer (256 bytes + 5 merges + 10 DeepSeek special tokens = 271).
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    tokens.reserve(kVocab);
    types.reserve(kVocab);
    for (int b = 0; b < 256; ++b) {
        tokens.push_back(amiom::tokenizer_detail::unicode_byte_to_utf8(static_cast<std::uint8_t>(b)));
        types.push_back(1);
    }
    for (const char* t : {"ab", "abc", "Ġt", "he", "Ġthe"}) {
        tokens.emplace_back(t);
        types.push_back(1);
    }
    tokens.emplace_back("<｜begin▁of▁sentence｜>");
    types.push_back(3);
    tokens.emplace_back("<｜end▁of▁sentence｜>");
    types.push_back(3);
    for (const char* sp :
         {"<｜User｜>",
          "<｜Assistant｜>",
          "<｜System｜>",
          "<｜latest_reminder｜>",
          "<think>",
          "</think>",
          "｜DSML｜",
          "<｜deepseek_image｜>"}) {
        tokens.emplace_back(sp);
        types.push_back(4);
    }

    w.add_string("tokenizer.ggml.model", "gpt2");
    w.add_string("tokenizer.ggml.pre", "joyai-llm");
    w.add_array_string("tokenizer.ggml.tokens", tokens);
    w.add_array_i32("tokenizer.ggml.token_type", types);
    const std::vector<std::string> merges{"a b", "ab c", "Ġ t", "h e", "Ġt he"};
    w.add_array_string("tokenizer.ggml.merges", merges);
    w.add_u32("tokenizer.ggml.bos_token_id", 261);
    w.add_u32("tokenizer.ggml.eos_token_id", 262);

    auto embd = make_bf16_payload(kDim * kVocab, 0.05f, 1);
    auto lm_head = make_bf16_payload(kDim * kVocab, 0.005f, 2);
    // Bias dim 0 positive in embeddings and lm_head[EOS] > lm_head[</think>] > noise so greedy turns close
    // deterministically with zero render_mismatch while temperature=1.0 sampling produces non-empty text.
    const std::uint16_t pos_one = BFloat16::from_float_rne(1.0f).bits;
    const std::uint16_t pos_eos = BFloat16::from_float_rne(0.08f).bits;
    const std::uint16_t pos_think_end = BFloat16::from_float_rne(0.06f).bits;
    for (std::size_t v = 0; v < kVocab; ++v) {
        std::memcpy(embd.data() + (v * kDim) * 2u, &pos_one, 2u);
    }
    std::memcpy(lm_head.data() + (262u * kDim) * 2u, &pos_eos, 2u);
    std::memcpy(lm_head.data() + (268u * kDim) * 2u, &pos_think_end, 2u);
    w.add_tensor("token_embd.weight", Type::BF16, {kDim, kVocab}, std::move(embd));
    w.add_tensor("output_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));
    w.add_tensor("output.weight", Type::BF16, {kDim, kVocab}, std::move(lm_head));

    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const int s = static_cast<int>(l + 10);
        w.add_tensor(p + "attn_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));
        w.add_tensor(p + "attn_q_a_norm.weight", Type::F32, {kQLora}, make_f32_payload(kQLora, 1.0f));
        w.add_tensor(p + "attn_kv_a_norm.weight", Type::F32, {kHeadDim}, make_f32_payload(kHeadDim, 1.0f));
        w.add_tensor(p + "ffn_norm.weight", Type::F32, {kDim}, make_f32_payload(kDim, 1.0f));
        w.add_tensor(p + "attn_sinks.weight", Type::F32, {kHeads}, make_f32_payload(kHeads, 0.1f));

        w.add_tensor(p + "attn_q_a.weight", Type::BF16, {kDim, kQLora}, make_bf16_payload(kDim * kQLora, 0.03f, s + 1));
        w.add_tensor(
            p + "attn_q_b.weight",
            Type::BF16,
            {kQLora, kHeads * kHeadDim},
            make_bf16_payload(kQLora * kHeads * kHeadDim, 0.02f, s + 2));
        w.add_tensor(
            p + "attn_kv.weight", Type::BF16, {kDim, kHeadDim}, make_bf16_payload(kDim * kHeadDim, 0.03f, s + 3));
        w.add_tensor(
            p + "attn_output_a.weight",
            Type::BF16,
            {kGroupIn, kOLora, kOGroups},
            make_bf16_payload(kGroupIn * kOLora * kOGroups, 0.02f, s + 4));
        w.add_tensor(
            p + "attn_output_b.weight",
            Type::BF16,
            {kOGroups * kOLora, kDim},
            make_bf16_payload(kOGroups * kOLora * kDim, 0.03f, s + 5));

        if (l == 1 || l == 2) {
            w.add_tensor(p + "attn_compressor_norm.weight", Type::F32, {kHeadDim}, make_f32_payload(kHeadDim, 1.0f));
            w.add_tensor(
                p + "attn_compressor_kv.weight",
                Type::BF16,
                {kDim, kHeadDim},
                make_bf16_payload(kDim * kHeadDim, 0.03f, s + 6));
            if (l == 1) {
                w.add_tensor(
                    p + "attn_compressor_gate.weight",
                    Type::BF16,
                    {kDim, kHeadDim},
                    make_bf16_payload(kDim * kHeadDim, 0.03f, s + 7));
            }
            w.add_tensor(
                p + "indexer.attn_k.weight",
                Type::BF16,
                {kHeadDim, kIdxHeadDim},
                make_bf16_payload(kHeadDim * kIdxHeadDim, 0.03f, s + 8));
            w.add_tensor(p + "indexer.k_norm.weight", Type::F32, {kIdxHeadDim}, make_f32_payload(kIdxHeadDim, 1.0f));
        }
        if (l == 1 || l == 2 || l == 3) {
            w.add_tensor(
                p + "indexer.attn_q_b.weight",
                Type::BF16,
                {kQLora, kIdxHeads * kIdxHeadDim},
                make_bf16_payload(kQLora * kIdxHeads * kIdxHeadDim, 0.02f, s + 9));
            w.add_tensor(
                p + "indexer.proj.weight",
                Type::BF16,
                {kDim, kIdxHeads},
                make_bf16_payload(kDim * kIdxHeads, 0.03f, s + 10));
        }

        w.add_tensor(
            p + "hc_attn_fn.weight",
            Type::F32,
            {kHcMult * kDim, kHcMix},
            make_f32_payload(kHcMult * kDim * kHcMix, 0.001f));
        w.add_tensor(p + "hc_attn_base.weight", Type::F32, {kHcMix}, make_f32_payload(kHcMix, 0.0f));
        w.add_tensor(p + "hc_attn_scale.weight", Type::F32, {3}, make_f32_payload(3, 0.01f));
        w.add_tensor(
            p + "hc_ffn_fn.weight",
            Type::F32,
            {kHcMult * kDim, kHcMix},
            make_f32_payload(kHcMult * kDim * kHcMix, 0.001f));
        w.add_tensor(p + "hc_ffn_base.weight", Type::F32, {kHcMix}, make_f32_payload(kHcMix, 0.0f));
        w.add_tensor(p + "hc_ffn_scale.weight", Type::F32, {3}, make_f32_payload(3, 0.01f));

        w.add_tensor(
            p + "ffn_gate_inp.weight", Type::BF16, {kDim, kExperts}, make_bf16_payload(kDim * kExperts, 0.05f, s + 11));
        w.add_tensor(p + "exp_probs_b.bias", Type::F32, {kExperts}, make_f32_payload(kExperts, 0.0f));
        w.add_tensor(
            p + "ffn_gate_shexp.weight", Type::BF16, {kDim, kInter}, make_bf16_payload(kDim * kInter, 0.03f, s + 12));
        w.add_tensor(
            p + "ffn_up_shexp.weight", Type::BF16, {kDim, kInter}, make_bf16_payload(kDim * kInter, 0.03f, s + 13));
        w.add_tensor(
            p + "ffn_down_shexp.weight", Type::BF16, {kInter, kDim}, make_bf16_payload(kInter * kDim, 0.03f, s + 14));

        w.add_tensor(
            p + "ffn_gate_exps.weight",
            Type::MXFP4,
            {kDim, kInter, kExperts},
            make_mxfp4_payload(kInter, kDim, kExperts, s + 15));
        w.add_tensor(
            p + "ffn_up_exps.weight",
            Type::MXFP4,
            {kDim, kInter, kExperts},
            make_mxfp4_payload(kInter, kDim, kExperts, s + 16));
        w.add_tensor(
            p + "ffn_down_exps.weight",
            Type::MXFP4,
            {kInter, kDim, kExperts},
            make_mxfp4_payload(kDim, kInter, kExperts, s + 17));
    }

    w.write(path);
    return path;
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

ClientResponse send_http(std::uint16_t port, const std::string& req, std::chrono::duration<double> timeout = 30s) {
    TestClient c(port);
    REQUIRE(c.connected());
    REQUIRE(c.send(req));
    return c.read_response(slack(timeout));
}

ClientResponse send_tls(
    std::uint16_t port,
    const std::string& ca_path,
    const std::string& req,
    std::chrono::duration<double> timeout = 30s) {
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

}  // namespace

TEST_SUITE("device") {
    // Disk writes (~64 MiB): ROCm libamd_comgr fatbin/JIT temp files in $TMPDIR on build/amiom child hipBLASLt init.
    TEST_CASE("device_server_e2e: 1-GPU HTTP & OpenSSL TLS end-to-end against real build/amiom") {
        // Note: synthetic 4-layer DS4.1 GGUF is < 2 MiB; ROCm amd_comgr JIT may write ~60 MiB on cold compile
        // into $TMPDIR/comgr-* (within docs/TESTING_MANUAL.md's 64 MiB cap with reason).
        TempDir dir;
        const std::filesystem::path gguf_path = write_tiny_ds41_gguf(dir.root() / "tiny_ds41.gguf");
        const TestCert cert = make_test_cert(dir, "e2e");

        const std::string api_key = "amiom-e2e-secret";
        const std::string auth_hdr = "Authorization: Bearer " + api_key + "\r\n";

        const json engine_sets = json::array(
            {"model=" + gguf_path.string(),
             "device.ids=[0]",
             "context_length=2048",
             "prefill.chunk_tokens=64",
             "prefill.shared_chunk_tokens=64",
             "memory.cap_mib=4096",
             "prompt_cache.host.mib=64",
             "prompt_cache.min_tokens=4",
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
            "auth.keys=[\"" + api_key + "\"]",
            "--set",
            "log.cache=all",
            "--set",
            "defaults.thinking=false",
            "--set",
            "sampling.thinking_overrides=false",
            "--set",
            "engine.command=[\"" + std::string(AMIOM_BIN) + "\"]",
            "--set",
            "engine.set=" + engine_sets.dump(),
            "--set",
            "engine.stop_timeout_s=30"};

        Subprocess srv(argv);
        const auto startup_deadline = Subprocess::Clock::now() + std::chrono::seconds(60);

        // Wait for both HTTP and HTTPS listening addresses and engine_ready.
        std::uint16_t http_port = 0;
        std::uint16_t https_port = 0;
        bool engine_ready = false;

        while ((!http_port || !https_port || !engine_ready) && Subprocess::Clock::now() < startup_deadline) {
            auto line = srv.wait_line(
                Subprocess::Stream::out,
                [&](const std::string& l) {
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
            REQUIRE_MESSAGE(line.has_value(), "amiom-server did not reach ready in time");
            if (!(line)) {
                std::abort();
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

        // 1. /health (unauthenticated) over HTTP and TLS 1.2+.
        {
            const auto r_http = send_http(http_port, http_req("GET", "/health"));
            REQUIRE(r_http.status == 200);
            const auto r_tls = send_tls(https_port, cert.cert_path, http_req("GET", "/health"));
            REQUIRE(r_tls.status == 200);
            // Verify TLS 1.1 is rejected (TLS 1.2+ enforced).
            TlsClient old_tls{cert.cert_path};
            old_tls.max_version = TLS1_1_VERSION;
            TestClient c_old(https_port, old_tls);
            CHECK(!c_old.connected());
        }

        // 2. Bearer auth: 401 without key, 200 with key over HTTP and TLS.
        {
            CHECK(send_http(http_port, http_req("GET", "/v1/models")).status == 401);
            CHECK(send_tls(https_port, cert.cert_path, http_req("GET", "/v1/models")).status == 401);
            const auto ok_http = send_http(http_port, http_req("GET", "/v1/models", "", auth_hdr));
            REQUIRE(ok_http.status == 200);
            const json models = json::parse(ok_http.body);
            CHECK(models.at("object") == "list");
            REQUIRE(!models.at("data").empty());
            const auto ok_tls = send_tls(https_port, cert.cert_path, http_req("GET", "/v1/models", "", auth_hdr));
            REQUIRE(ok_tls.status == 200);
        }

        // 3. /v1/chat/completions: non-streaming + SSE streaming + DSML tools + GBNF JSON response_format.
        {
            // Non-streaming JSON over HTTP.
            const json req_ns = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"messages", {{{"role", "user"}, {"content", "hello"}}}},
                {"max_tokens", 8},
                {"seed", 42}};
            const auto r_ns = send_http(http_port, http_req("POST", "/v1/chat/completions", req_ns.dump(), auth_hdr));
            REQUIRE(r_ns.status == 200);
            const json j_ns = json::parse(r_ns.body);
            CHECK(j_ns.at("object") == "chat.completion");
            CHECK(j_ns.at("usage").at("completion_tokens").get<int>() >= 1);

            // Streaming SSE over TLS.
            const json req_sse = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"messages", {{{"role", "user"}, {"content", "stream me"}}}},
                {"stream", true},
                {"stream_options", {{"include_usage", true}}},
                {"max_tokens", 8},
                {"seed", 43}};
            const auto r_sse = send_tls(
                https_port, cert.cert_path, http_req("POST", "/v1/chat/completions", req_sse.dump(), auth_hdr));
            REQUIRE(r_sse.status == 200);
            const auto sse = parse_sse(r_sse.body);
            REQUIRE(sse.problem.empty());
            REQUIRE(!sse.data().empty());
            CHECK(sse.data().back() == "[DONE]");

            // GBNF Output Constraint: json_object (over HTTP).
            const json req_json = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"messages", {{{"role", "user"}, {"content", "return json"}}}},
                {"response_format", {{"type", "json_object"}}},
                {"max_tokens", 24},
                {"seed", 44}};
            const auto r_json =
                send_http(http_port, http_req("POST", "/v1/chat/completions", req_json.dump(), auth_hdr));
            REQUIRE(r_json.status == 200);
            const json j_json = json::parse(r_json.body);
            const std::string content_json = j_json.at("choices").at(0).at("message").at("content").get<std::string>();
            CHECK(!content_json.empty());
            if (j_json.at("choices").at(0).at("finish_reason") == "stop") {
                CHECK(json::accept(content_json));
            } else {
                const auto first_non_ws = content_json.find_first_not_of(" \t\r\n");
                CHECK((first_non_ws == std::string::npos || content_json[first_non_ws] == '{'));
            }

            // GBNF Output Constraint: DSML tool call (tool_choice: required).
            const json req_tool = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"messages", {{{"role", "user"}, {"content", "call echo"}}}},
                {"tools",
                 json::array(
                     {{{"type", "function"},
                       {"function",
                        {{"name", "echo"},
                         {"parameters",
                          {{"type", "object"},
                           {"properties", {{"x", {{"type", "string"}}}}},
                           {"required", json::array({"x"})}}}}}}})},
                {"tool_choice", "required"},
                {"parallel_tool_calls", false},
                {"temperature", 0},
                {"max_tokens", 200},
                {"seed", 45}};
            const auto r_tool =
                send_http(http_port, http_req("POST", "/v1/chat/completions", req_tool.dump(), auth_hdr));
            CAPTURE(r_tool.body);
            REQUIRE(r_tool.status == 200);
            const json j_tool = json::parse(r_tool.body);
            const auto& tool_choice = j_tool.at("choices").at(0);
            const std::string tool_fr = tool_choice.at("finish_reason").get<std::string>();
            CHECK(tool_fr != "stop");
            if (tool_fr == "tool_calls") {
                const auto& calls = tool_choice.at("message").at("tool_calls");
                REQUIRE(calls.is_array());
                REQUIRE(!calls.empty());
                CHECK(calls.at(0).at("function").at("name") == "echo");
                CHECK(json::accept(calls.at(0).at("function").at("arguments").get<std::string>()));
            } else {
                CHECK(tool_fr == "length");
                const auto& msg = tool_choice.at("message");
                const bool content_empty =
                    !msg.contains("content") || msg.at("content").is_null() ||
                    (msg.at("content").is_string() && msg.at("content").get<std::string>().empty());
                CHECK(content_empty);
            }
        }

        // 4. /v1/responses: OpenAI dialect (non-stream + stream), input_tokens, compact.
        {
            const json req_resp = {
                {"model", "deepseek-v4.1-flash"},
                {"input", "hello responses"},
                {"reasoning", {{"effort", "none"}}},
                {"max_output_tokens", 8}};
            const auto r_resp =
                send_tls(https_port, cert.cert_path, http_req("POST", "/v1/responses", req_resp.dump(), auth_hdr));
            REQUIRE(r_resp.status == 200);
            const json j_resp = json::parse(r_resp.body);
            CHECK(j_resp.at("object") == "response");

            const auto r_tok =
                send_http(http_port, http_req("POST", "/v1/responses/input_tokens", req_resp.dump(), auth_hdr));
            REQUIRE(r_tok.status == 200);
            const json j_tok = json::parse(r_tok.body);
            CHECK(j_tok.at("object") == "response.input_tokens");
            CHECK(j_tok.at("input_tokens").get<int>() > 0);

            const json req_cmp = {{"model", "deepseek-v4.1-flash"}, {"input", "summarize this short turn"}};
            const auto r_cmp =
                send_http(http_port, http_req("POST", "/v1/responses/compact", req_cmp.dump(), auth_hdr));
            REQUIRE(r_cmp.status == 200);
            const json j_cmp = json::parse(r_cmp.body);
            CHECK(j_cmp.at("object") == "response.compaction");
            REQUIRE(!j_cmp.at("output").empty());
        }

        // 5. /v1/ttiom/cache (GET/PUT/DELETE) + X-Ttiom-Cache-Entry + ttiom:cache + post-restore chat & thinking.
        {
            // Chat mode multi-turn with X-Ttiom-Cache-Entry + ttiom:cache.
            const json noop_tools = json::array(
                {{{"type", "function"},
                  {"function",
                   {{"name", "noop"},
                    {"parameters",
                     {{"type", "object"}, {"properties", json::object()}, {"additionalProperties", false}}}}}}});
            const std::string chat_hdr = auth_hdr + "X-Ttiom-Cache-Entry: e2e-chat\r\n";
            const json t1 = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"ttiom:cache", {{"ttl", "1h"}}},
                {"tools", noop_tools},
                {"messages",
                 {{{"role", "system"}, {"content", "You are a concise assistant with stable system instructions."}},
                  {{"role", "user"}, {"content", "First turn message for prompt cache entry."}}}},
                {"temperature", 0},
                {"max_tokens", 16},
                {"seed", 100}};
            const auto r1 = send_http(http_port, http_req("POST", "/v1/chat/completions", t1.dump(), chat_hdr));
            REQUIRE(r1.status == 200);
            const json j1 = json::parse(r1.body);
            CHECK(j1.contains("ttiom:cache"));
            CHECK(j1.at("choices").at(0).at("finish_reason") == "stop");
            const std::string reply1 = j1.at("choices").at(0).at("message").at("content").is_string()
                                           ? j1.at("choices").at(0).at("message").at("content").get<std::string>()
                                           : "";

            const json t2 = {
                {"model", "deepseek-v4.1-flash"},
                {"thinking", {{"type", "disabled"}}},
                {"tools", noop_tools},
                {"messages",
                 {{{"role", "system"}, {"content", "You are a concise assistant with stable system instructions."}},
                  {{"role", "user"}, {"content", "First turn message for prompt cache entry."}},
                  {{"role", "assistant"}, {"content", reply1}},
                  {{"role", "user"}, {"content", "Second turn."}}}},
                {"temperature", 0},
                {"max_tokens", 16},
                {"seed", 101}};
            const auto r2 = send_http(http_port, http_req("POST", "/v1/chat/completions", t2.dump(), chat_hdr));
            REQUIRE(r2.status == 200);
            const json j2 = json::parse(r2.body);
            CHECK(j2.at("choices").at(0).at("finish_reason") == "stop");
            CHECK(j2.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>() > 0);

            // Thinking mode multi-turn with X-Ttiom-Cache-Entry (tools declared so drop_thinking is false).
            const std::string think_hdr = auth_hdr + "X-Ttiom-Cache-Entry: e2e-think\r\n";
            const json th1 = {
                {"model", "deepseek-v4.1-flash"},
                {"reasoning_effort", 50},
                {"tools", noop_tools},
                {"messages",
                 {{{"role", "system"}, {"content", "Stable thinking system prompt for cache restore test."}},
                  {{"role", "user"}, {"content", "First thinking turn."}}}},
                {"temperature", 0},
                {"max_tokens", 16},
                {"seed", 102}};
            const auto rth1 = send_http(http_port, http_req("POST", "/v1/chat/completions", th1.dump(), think_hdr));
            REQUIRE(rth1.status == 200);
            const json jth1 = json::parse(rth1.body);
            CHECK(jth1.at("choices").at(0).at("finish_reason") == "stop");
            const json& mth1 = jth1.at("choices").at(0).at("message");
            const std::string rc1 = mth1.contains("reasoning_content") && mth1["reasoning_content"].is_string()
                                        ? mth1["reasoning_content"].get<std::string>()
                                        : "";
            const std::string ct1 =
                mth1.contains("content") && mth1["content"].is_string() ? mth1["content"].get<std::string>() : "";

            const json th2 = {
                {"model", "deepseek-v4.1-flash"},
                {"reasoning_effort", 50},
                {"tools", noop_tools},
                {"messages",
                 {{{"role", "system"}, {"content", "Stable thinking system prompt for cache restore test."}},
                  {{"role", "user"}, {"content", "First thinking turn."}},
                  {{"role", "assistant"}, {"content", ct1}, {"reasoning_content", rc1}},
                  {{"role", "user"}, {"content", "Second thinking turn."}}}},
                {"temperature", 0},
                {"max_tokens", 16},
                {"seed", 103}};
            const auto rth2 = send_http(http_port, http_req("POST", "/v1/chat/completions", th2.dump(), think_hdr));
            REQUIRE(rth2.status == 200);
            const json jth2 = json::parse(rth2.body);
            CHECK(jth2.at("choices").at(0).at("finish_reason") == "stop");
            CHECK(jth2.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>() > 0);

            // Cache CRUD: GET /v1/ttiom/cache, GET/PUT/DELETE /v1/ttiom/cache/{entry}.
            const auto c_list = send_http(http_port, http_req("GET", "/v1/ttiom/cache", "", auth_hdr));
            REQUIRE(c_list.status == 200);
            CHECK(json::parse(c_list.body).at("object") == "ttiom.cache");

            const auto c_get = send_http(http_port, http_req("GET", "/v1/ttiom/cache/e2e-chat", "", auth_hdr));
            REQUIRE(c_get.status == 200);
            CHECK(json::parse(c_get.body).at("object") == "ttiom.cache.entry");

            const auto c_put = send_http(
                http_port, http_req("PUT", "/v1/ttiom/cache/e2e-fork", R"({"from":"e2e-chat","ttl":"30m"})", auth_hdr));
            REQUIRE(c_put.status == 200);

            const auto c_del = send_http(http_port, http_req("DELETE", "/v1/ttiom/cache/e2e-fork", "", auth_hdr));
            REQUIRE(c_del.status == 200);
            CHECK(json::parse(c_del.body).at("deleted") == true);
        }

        // 6. Clean SIGTERM shutdown -> exit 0, and verify zero render_mismatch in stdout logs.
        srv.signal(SIGTERM);
        const auto fin = srv.finish(Subprocess::Clock::now() + std::chrono::seconds(30));
        CHECK(fin.exit_code == 0);
        for (const auto& l : fin.out) {
            const json j = json::parse(l.text, nullptr, false);
            if (j.is_object()) {
                CHECK_MESSAGE(j.value("type", "") != "render_mismatch", "unexpected render_mismatch: ", l.text);
            }
        }
    }

    // Disk writes (~64 MiB): ROCm libamd_comgr fatbin/JIT temp files in $TMPDIR on build/amiom child hipBLASLt init.
    TEST_CASE("device_server_e2e: Open Responses dialect streaming over HTTP") {
        // Note: synthetic 4-layer DS4.1 GGUF is < 2 MiB; ROCm amd_comgr JIT may write ~60 MiB on cold compile
        // into $TMPDIR/comgr-* (within docs/TESTING_MANUAL.md's 64 MiB cap with reason).
        TempDir dir;
        const std::filesystem::path gguf_path = write_tiny_ds41_gguf(dir.root() / "tiny_ds41_or.gguf");
        const json engine_sets = json::array(
            {"model=" + gguf_path.string(),
             "device.ids=[0]",
             "context_length=2048",
             "prefill.chunk_tokens=64",
             "prefill.shared_chunk_tokens=64",
             "memory.cap_mib=4096",
             "prompt_cache.host.mib=32",
             "moe.host_fill=true"});

        const std::vector<std::string> argv{
            AMIOM_SERVER_BIN,
            "--set",
            "listen.http=127.0.0.1:0",
            "--set",
            "responses.dialect=openresponses",
            "--set",
            "engine.command=[\"" + std::string(AMIOM_BIN) + "\"]",
            "--set",
            "engine.set=" + engine_sets.dump(),
            "--set",
            "engine.stop_timeout_s=30"};

        Subprocess srv(argv);
        const auto deadline = Subprocess::Clock::now() + std::chrono::seconds(60);
        std::uint16_t port = 0;
        bool ready = false;
        while ((!port || !ready) && Subprocess::Clock::now() < deadline) {
            auto line = srv.wait_line(
                Subprocess::Stream::out,
                [&](const std::string& l) {
                    const json j = json::parse(l, nullptr, false);
                    if (!j.is_object()) {
                        return false;
                    }
                    const std::string type = j.value("type", "");
                    return (type == "listening" && port == 0) || (type == "engine_ready" && !ready);
                },
                deadline);
            REQUIRE(line.has_value());
            if (!(line)) {
                std::abort();
            }
            const json j = json::parse(line->text, nullptr, false);
            if (j.value("type", "") == "listening") {
                port = parse_port_from_addr(j.value("address", ""));
            } else if (j.value("type", "") == "engine_ready") {
                ready = true;
            }
        }
        REQUIRE(port != 0);
        REQUIRE(ready);

        const json req = {
            {"model", "deepseek-v4.1-flash"},
            {"input", "open responses test"},
            {"reasoning", {{"effort", "high"}}},
            {"stream", true},
            {"max_output_tokens", 16},
            {"seed", 46}};
        const auto r = send_http(port, http_req("POST", "/v1/responses", req.dump()));
        CAPTURE(r.body);
        REQUIRE(r.status == 200);
        const auto sse = parse_sse(r.body, /*events=*/true);
        REQUIRE(sse.problem.empty());
        bool saw_or_reasoning = false;
        bool saw_openai_reasoning = false;
        bool saw_terminal = false;
        for (const auto& item : sse.items) {
            if (item.event == "response.reasoning.delta" || item.event == "response.reasoning.done") {
                saw_or_reasoning = true;
            }
            if (item.event == "response.reasoning_text.delta" || item.event == "response.reasoning_text.done") {
                saw_openai_reasoning = true;
            }
            if (item.event == "response.completed" || item.event == "response.incomplete") {
                saw_terminal = true;
            }
        }
        CHECK(!saw_openai_reasoning);
        CHECK(saw_or_reasoning);
        CHECK(saw_terminal);

        srv.signal(SIGTERM);
        CHECK(srv.finish(Subprocess::Clock::now() + std::chrono::seconds(30)).exit_code == 0);
    }
}
