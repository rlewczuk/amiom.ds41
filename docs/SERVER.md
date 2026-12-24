# The amiom server

`build/amiom-server` serves DeepSeek-V4.1-Flash (`deepseek-v4.1-flash`) on AMD RDNA4 (`gfx1201`) hosts over HTTP/1.1 and OpenSSL TLS (TLS 1.2+), through the OpenAI Chat Completions, Models, Responses (OpenAI and Open Responses dialects), and Prompt Cache APIs. It is strictly pure-host C++20: `amiom_server` and `build/amiom-server` never link `libamiom`, `amiom_engine`, HIP/ROCm, or `libpython*`. All GPU execution runs inside the supervised `build/amiom` child over Protocol 6 JSONL stdio.

The code: `app/server_main.cpp` (CLI, exit codes), `src/server/` (`amiom_server`: HTTP/1.1, OpenSSL TLS, config, JSONL log, supervisor, scheduler, API-neutral generation core, Chat Completions, Responses, Models, and `/v1/ttiom/cache`), `src/protocol/` (`amiom_protocol`), `src/chat/` (`amiom_chat`: DeepSeek `1214` chat template, DSML output parser, and GBNF `Output Constraint` builder). Tests: `test/server/`.

Terms: a **Request** is one API call, served as one engine request in one **Session** of `build/amiom` (`docs/engine.md`); a **Conversation** spans multiple Requests and binds to a **Cache Entry** in the engine's **Prompt Cache** via session headers or `ttiom:cache` (`GLOSSARY.md`, `docs/PROMPT-CACHE.md`).

## Building and running

```sh
cmake --preset default
cmake --build build --target amiom amiom-server
build/amiom-server [--config FILE] [--set KEY=VALUE]... [--print-config] [--version] [--help]
```

- `--config FILE`: JSON object of config keys; dotted prefixes are nested objects (`{"listen": {"http": "127.0.0.1:9000"}}` equals `--set listen.http=127.0.0.1:9000`). At most once.
- `--set KEY=VALUE`: one key; value is parsed as JSON, else taken as a plain string.
- **Precedence:** defaults → `--config` file → `--set` in CLI order.
- `--print-config`: prints the resolved `config` JSON line to stdout and exits `0` without opening sockets, reading `tls.*`/`auth.keys_file`, or starting the engine.
- `--version` / `--help`: prints version or usage to stdout and exits `0`.
- Runs in the foreground until `SIGTERM` or `SIGINT`. Logs are JSON lines on stdout; `engine.reset_command` output goes to stderr.

| Exit | When |
|:--|:--|
| `0` | Clean shutdown after `SIGTERM`/`SIGINT`; `--help`, `--version`, `--print-config` |
| `1` | Fatal error: `bind_failed`, `engine_not_executable` (engine exited `64`, `126`, or `127` before `config`), `engine_bad_config` (exit `2` before `ready`), `engine_protocol_mismatch`, `engine_unknown_model`, or `startup_failed` |
| `2` | `bad_config`: invalid option, unknown key, wrong type/range, unreadable `auth.keys_file`, or invalid `tls.cert`/`tls.key` |

## Supervision on `gpu3` / `gpu4` (`scripts/device-run`)

On shared 4× R9700 hosts (`gpu3`, `gpu4`), `build/amiom` must run under `scripts/device-run --all-gpus --ram`, which acquires `gpu0`..`gpu3` and `ram` in strict lock order and manages `ROCR_VISIBLE_DEVICES` and timeouts. Reference configs live in `configs/`:

- `configs/amiom-server.device-run.json` — shared-host supervision via `scripts/device-run --all-gpus --ram --timeout 604800 -- build/amiom`
- `configs/amiom-server.prod.json` — dedicated-host HTTP serving supervising `build/amiom` directly
- `configs/amiom-server.https.json` — dedicated-host HTTPS (TLS 1.2+) with bearer API key file (`auth.keys_file`)

Start from the checkout root (paths in `engine.command` are relative to the working directory):

```sh
build/amiom-server --config configs/amiom-server.device-run.json
```

Key supervision settings for AMD R9700 hosts:

- `engine.command`: `["scripts/device-run", "--all-gpus", "--ram", "--timeout", "604800", "--", "build/amiom"]`.
- `engine.reset_command`: `[]` (empty; `device-run` manages locks and cleanup).
- `engine.stop_timeout_s`: `360` (covers `device-run`'s `TTIOM_KILL_GRACE` and graceful GPU teardown; avoids premature `SIGKILL`).
- `engine.set`: passes AMD engine keys directly to `build/amiom`, including `device.ids=[0,1,2,3]`, `engram_file=...`, `drafter=embedded|off`, `prefill.keep_tokens=2560`, `sessions=1..16`, `context_length` (up to `1048576`), and `prompt_cache.host.mib`.
- **Lock-busy exit `75`**: if GPU/RAM locks stay busy past `device-run`'s `--wait`, `device-run` exits `75`. The supervisor treats `75` as a transient restartable failure (`/health` reports `restarting`, queued Requests stay parked, and the supervisor retries with backoff).
- **Fatal pre-`config` exits (`64`, `126`, `127`)**: bad `device-run` invocation/lock-order violation (`64`) or missing/unexecutable binary (`126`/`127`) before `config` stops the server immediately with exit `1`.
- **Inside CTest GPU jobs**: tests already launched under `scripts/device-run` (such as `device_server_e2e` and `model_server_4gpu`) spawn `build/amiom` directly without nested `device-run` so held GPU locks are never widened (`docs/TESTING_MANUAL.md`).

Validate any config before deployment:

```sh
build/amiom-server --config configs/amiom-server.device-run.json --print-config
```

## Configuration

Every key is shown by `--print-config`. Durations are seconds (fractions allowed). Addresses are `<IPv4>:<port>`, `[<IPv6>]:<port>`, `localhost:<port>`, or `""` (disabled); port `0` binds an ephemeral port logged in the `listening` event.

| Key | Type, default | Effect |
|:--|:--|:--|
| `auth.keys` | list of non-empty strings, `[]` | Bearer API keys (redacted in logs); empty here and in `auth.keys_file` disables auth |
| `auth.keys_file` | path, `""` | File of bearer API keys (one per line), read once at startup |
| `constraints.response_format` | bool, `true` | Enforce `json_object`/`json_schema` via GBNF `Output Constraint` |
| `constraints.tool_calls` | bool, `true` | Enforce DSML tool calls via GBNF `Output Constraint` when tools are declared |
| `defaults.effort` | `minimal`..`ultra`, `"high"` | Default thinking effort when a Request names none |
| `defaults.max_tokens.chat` | int ≥ 1, `8192` | Default `max_tokens` in chat mode |
| `defaults.max_tokens.thinking` | int ≥ 1, `65536` | Default `max_tokens` in thinking mode (`effort < 100`) |
| `defaults.max_tokens.max` | int ≥ 1, `131072` | Default `max_tokens` in thinking mode at `max`/`ultra` or integer `100` |
| `defaults.temperature` | number `0..2`, unset (`1.0`) | Default `temperature` |
| `defaults.top_p` | number `(0, 1]`, unset (`1.0`) | Default `top_p` |
| `defaults.presence_penalty.{chat,thinking}` | number `-2..2`, unset (`0`) | Default `presence_penalty` per mode |
| `defaults.thinking` | bool, `true` | Default thinking mode when neither `thinking` nor effort is specified |
| `engine.command` | non-empty list; `amiom` beside `amiom-server` | Engine argv |
| `engine.config` | path, `""` | Passed as `--config FILE` to the engine |
| `engine.reset_command` | list, `[]` | Optional post-failure reset command (leave `[]` on `gpu3`/`gpu4`) |
| `engine.set` | list of `KEY=VALUE`, `[]` | Passed as `--set KEY=VALUE` to `build/amiom` |
| `engine.startup_timeout_s` | seconds > 0, `600` | Startup deadline before kill + restart |
| `engine.stop_timeout_s` | seconds > 0, `60` | Graceful stop wait before `SIGKILL` (set `360` with `device-run`) |
| `limits.body_bytes` | int ≥ 1, `33554432` | Max HTTP request body (larger → `413`) |
| `limits.connections` | int `1..4096`, `128` | Max concurrent connections across HTTP + HTTPS |
| `limits.header_timeout_s` | seconds > 0, `10` | Header / TLS handshake / body progress timeout (`408`) |
| `limits.idle_timeout_s` | seconds > 0, `30` | Keep-alive idle timeout |
| `limits.send_timeout_s` | seconds > 0, `30` | Socket write timeout before client disconnect |
| `listen.http` | address, `"127.0.0.1:8080"` | Plain HTTP listener (`""` to disable) |
| `listen.https` | address, `""` | OpenSSL TLS 1.2+ listener (requires `tls.cert` and `tls.key`) |
| `log.access` | bool, `true` | Emit one `access` JSON line per Request |
| `log.cache` | `off`, `breaks`, `all`; `"breaks"` | Log `cache_break`, `render_mismatch`, and (with `all`) per-Request `cache` lines |
| `log.engine` | `all`, `warnings`, `off`; `"warnings"` | Engine stderr forwarding level |
| `log.level` | `warning`, `info`, `debug`; `"info"` | Server log level |
| `log.traffic` | `off`, `http`, `all`; `"off"` | Log HTTP bodies/SSE (`http`) and engine protocol lines (`all`) |
| `model.id` | string, `""` | Served model name (`""` adopts `ready.model`, i.e., `deepseek-v4.1-flash`) |
| `model.aliases` | list of strings, `[]` | Additional accepted model names |
| `nonstream.keepalive_s` | seconds > 0, `60` | Whitespace keep-alive interval for long non-streaming Requests |
| `prompt_cache.api` | bool, `true` | Enable `/v1/ttiom/cache` endpoints |
| `queue.max` | int `0..100000`, `64` | Max queued Requests (overflow → `429`) |
| `queue.timeout_s` | seconds ≥ 0, `0` | Queue wait timeout (`503 server_is_overloaded`; `0` = off) |
| `responses.compress_reasoning` | bool, `false` | Zlib-compress `reasoning.encrypted_content` |
| `responses.dialect` | `openai`, `openresponses`; `"openai"` | Reasoning SSE event naming on `/v1/responses` |
| `sampling.thinking_overrides` | bool, `true` | Override `temperature` / floor `top_p` in thinking mode |
| `sampling.thinking.{temperature,min_top_p}` | `1.0`, `0.95` | Thinking-mode sampling overrides |
| `server.shutdown_grace_s` | seconds ≥ 0, `30` | Grace period for in-flight Requests on `SIGTERM`/`SIGINT` |
| `stream.keepalive_s` | seconds > 0, `15` | SSE keep-alive interval before first output token |
| `tls.cert`, `tls.key` | path, `""` | PEM certificate chain and unencrypted PEM private key for `listen.https` |

## Endpoints & Wire Compatibility

Wire paths, headers, and JSON fields remain verbatim compatible with `ttiom-server`:

- `POST /v1/chat/completions` — OpenAI Chat Completions (streaming SSE and non-streaming JSON), supporting `reasoning_effort` (`none`, `minimal`/`low` → `50`, `medium`/`high`/`xhigh` → `75`, `max`/`ultra` → `100`, or integer `1..100`), `thinking`, `prefix: true`, DSML tool calls, GBNF `response_format` and tool constraints, and `prompt_cache_hit_tokens`/`prompt_cache_miss_tokens`.
- `POST /v1/responses` — Stateless Responses API (OpenAI and Open Responses dialects), supporting `reasoning.effort` (string names or integer `1..100`), empty `reasoning` item round-trips (`<think></think>…`), `function_call`/`custom_tool_call`, and `text.format`.
- `POST /v1/responses/compact` and `POST /v1/responses/input_tokens`.
- `GET /v1/models`, `GET /v1/models/{id}`, `GET /health` (unauthenticated).
- `GET /v1/ttiom/cache`, `GET|PUT|DELETE /v1/ttiom/cache/{entry}`, `X-Ttiom-Cache-Entry`, `"ttiom:cache"`, and `"ttiom.cache*"` — passes through all additive AMD `DeviceBackend` / `DevicePromptCache` telemetry fields (`dspark`, `host_cpu_picks`, `host_pcie_picks`, `loaned_picks`, `ssd_expert_bytes`, `engram_nvme_bytes`, `SsdTier`, `PrefillCoalescer`) verbatim.

## `1214` Prompt, Tool & DSML Parity Rules

- **Special-token isolation**: Client text (messages, source code, tool results) is rendered as plain `parts` string runs so literal control/role/DSML markers never trigger state transitions.
- **Image-placeholder validation**: Raw `<｜deepseek_image｜>` inside ordinary text, reasoning, or tool-call fields is rejected with HTTP `400 invalid_value`.
- **UTF-8 & DSML byte-boundary safety**: Incomplete trailing UTF-8 byte sequences are buffered in `amiom_chat::OutputParser` before emitting deltas so streaming SSE and non-streaming JSON never emit U+FFFD replacement characters.
- **Tool-result ordering**: Tool results are joined by `tool_call_id` and serialized in original tool-call order even when results arrive out of order; incomplete tool calls truncated by `length` are omitted in Chat Completions and marked `status: "incomplete"` in Responses.
