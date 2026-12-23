# SPDX-License-Identifier: Apache-2.0
"""`server-smoke` subcommand: HTTP & TLS smoke suite for build/amiom-server."""

from __future__ import annotations

import argparse
import subprocess
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from amiom_eval.cli import engine_options_from_args
from amiom_eval.client import find_binary
from amiom_eval.http_client import ManagedServer, ServerClient


def _generate_self_signed_cert(out_dir: Path) -> tuple[Path, Path]:
    cert = out_dir / "smoke-cert.pem"
    key = out_dir / "smoke-key.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    return cert, key


def run_server_smoke(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    tls_cert: Path | None = None
    tls_key: Path | None = None
    if args.url:
        ctx: Any = nullcontext(None)
        base_url = str(args.url)
    else:
        default_sets = ["prompt_cache.host.mib=64"] if args.fake_backend else []
        opts = engine_options_from_args(args, default_sets=default_sets)
        server_bin = find_binary("amiom-server", args.server)
        if args.tls:
            tls_cert, tls_key = _generate_self_signed_cert(out_dir)
        ctx = ManagedServer(
            server_bin=server_bin,
            engine_opts=opts,
            tls_cert=tls_cert,
            tls_key=tls_key,
        )
        base_url = ""

    checks: dict[str, bool] = {}
    failures: list[str] = []
    details: dict[str, Any] = {}
    max_tokens = max(1, int(args.max_tokens))

    with ctx as srv:
        url = srv.base_url if srv is not None else base_url
        cli = ServerClient(
            url,
            ca_cert=args.ca_cert,
            insecure=bool(args.insecure or args.tls),
            api_key=args.api_key,
            timeout_s=float(args.timeout),
        )

        # 1. /health
        st_h, _, health = cli.health()
        ok_h = st_h == 200 and isinstance(health, dict) and health.get("status") in ("ok", "ready")
        checks["health"] = ok_h
        details["health"] = {"status_code": st_h, "body": health}
        if not ok_h:
            failures.append(f"/health failed: status={st_h} body={health}")

        # 2. /v1/models
        st_m, _, models = cli.models()
        ok_m = st_m == 200 and isinstance(models, dict) and len(models.get("data") or []) >= 1
        checks["models"] = ok_m
        details["models"] = {"status_code": st_m}
        if not ok_m:
            failures.append(f"/v1/models failed: status={st_m}")
        model_id = ((models.get("data") or [{}])[0].get("id")) if isinstance(models, dict) else "deepseek-v4.1-flash"
        model_id = model_id or "deepseek-v4.1-flash"

        # 3. /v1/chat/completions (non-SSE)
        st_c, _, chat = cli.chat_completions(
            {"model": model_id, "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": max_tokens},
            stream=False,
        )
        ok_c = st_c == 200 and isinstance(chat, dict) and len(chat.get("choices") or []) >= 1
        checks["chat_nonstream"] = ok_c
        if not ok_c:
            failures.append(f"/v1/chat/completions non-SSE failed: status={st_c}")

        # 4. /v1/chat/completions (SSE)
        st_s, _, chunks = cli.chat_completions(
            {"model": model_id, "messages": [{"role": "user", "content": "Stream hello."}], "max_tokens": max_tokens},
            stream=True,
        )
        ok_s = st_s == 200 and len(chunks) >= 1
        checks["chat_stream"] = ok_s
        details["chat_stream_chunks"] = len(chunks)
        if not ok_s:
            failures.append(f"/v1/chat/completions SSE failed: status={st_s} chunks={len(chunks)}")

        # 5. /v1/chat/completions (DSML tool declarations)
        st_t, _, chat_tools = cli.chat_completions(
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
                "max_tokens": max_tokens,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather for a city",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        },
                    }
                ],
            },
            stream=False,
        )
        ok_t = st_t == 200 and isinstance(chat_tools, dict) and "choices" in chat_tools
        checks["chat_tools"] = ok_t
        if not ok_t:
            failures.append(f"/v1/chat/completions tools failed: status={st_t}")

        # 6. /v1/chat/completions (GBNF Output Constraint json_object)
        st_j, _, chat_json = cli.chat_completions(
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Return JSON."}],
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
            },
            stream=False,
        )
        ok_j = st_j == 200 and isinstance(chat_json, dict) and "choices" in chat_json
        checks["chat_json_constraint"] = ok_j
        if not ok_j:
            failures.append(f"/v1/chat/completions json_object failed: status={st_j}")

        # 7. /v1/responses
        st_r, _, resp_body = cli.responses(
            {"model": model_id, "input": "Hello responses API.", "max_output_tokens": max_tokens},
            stream=False,
        )
        ok_r = st_r == 200 and isinstance(resp_body, dict) and "id" in resp_body
        checks["responses"] = ok_r
        if not ok_r:
            failures.append(f"/v1/responses failed: status={st_r} body={resp_body}")

        # 8. /v1/ttiom/cache
        st_k, _, cache_body = cli.cache_list()
        ok_k = st_k == 200 and isinstance(cache_body, dict)
        checks["cache_api"] = ok_k
        if not ok_k:
            failures.append(f"/v1/ttiom/cache failed: status={st_k}")

    passed = len(failures) == 0
    return {
        "passed": passed,
        "metrics": {
            "url": url,
            "tls": bool(args.tls or url.startswith("https://")),
            "checks_passed": sum(1 for v in checks.values() if v),
            "checks_total": len(checks),
        },
        "gates": {"passed": passed, "checks": checks, "failures": failures},
        "details": details,
    }
