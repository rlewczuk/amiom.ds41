# SPDX-License-Identifier: Apache-2.0
"""`multi-session` subcommand: continuous batching soak & telemetry gating."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from amiom_eval.cli import engine_options_from_args
from amiom_eval.client import EngineClient, find_binary
from amiom_eval.http_client import ManagedServer, ServerClient
from amiom_eval.telemetry import aggregate_finals, evaluate_telemetry_gates

PROFILES: dict[str, tuple[int, int]] = {
    "4x1m": (4, 1_048_576),
    "8x500k": (8, 524_288),
    "16x250k": (16, 262_144),
}


def _token_gaps_ms(tokens: list[dict[str, Any]]) -> list[float]:
    if len(tokens) <= 1:
        return []
    return [float(t.get("ms", 0.0) or 0.0) for t in tokens[1:]]


def _percentile(vals: list[float], q: float) -> float:
    return float(np.percentile(vals, q)) if vals else 0.0


def _synthetic_tokens(length: int, seed_offset: int) -> list[int]:
    n = max(2, length)
    return [0] + [65 + ((i + seed_offset) % 26) for i in range(n - 1)]


def run_multi_session(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    prof_sessions, prof_ctx = PROFILES.get(args.profile, (4, 64))
    sessions = int(args.sessions) if args.sessions is not None else prof_sessions
    num_requests = int(args.requests) if getattr(args, "requests", None) is not None else sessions
    decode_tokens = max(1, int(args.decode_tokens))
    if args.prompt_len is not None:
        prompt_len = int(args.prompt_len)
    elif args.profile is not None:
        prompt_len = max(2, prof_ctx - decode_tokens - 64)
    else:
        prompt_len = prof_ctx
    context_length = (
        int(args.context_length)
        if getattr(args, "context_length", None) is not None
        else (prof_ctx if args.profile is not None else None)
    )

    if args.via == "server":
        return _run_via_server(args, sessions, num_requests, prompt_len, decode_tokens, context_length)
    return _run_via_engine(args, sessions, num_requests, prompt_len, decode_tokens, context_length)


def _run_via_engine(
    args: argparse.Namespace,
    sessions: int,
    num_requests: int,
    prompt_len: int,
    decode_tokens: int,
    context_length: int | None,
) -> dict[str, Any]:
    extra = [f"sessions={sessions}"]
    if context_length is not None:
        extra.append(f"context_length={context_length}")
    opts = engine_options_from_args(args, extra_sets=extra)
    with EngineClient(opts) as client:
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=max(1, num_requests)) as pool:
            futs = [
                pool.submit(
                    client.generate,
                    req_id=f"ms_{i}",
                    tokens=_synthetic_tokens(prompt_len, i),
                    max_tokens=decode_tokens,
                    temperature=0.0,
                )
                for i in range(num_requests)
            ]
            results = [f.result() for f in futs]
        wall_s = max(1e-6, time.monotonic() - t0)
        thp_kb, proc_io = client.sample_proc()
        memory_ledger = client.memory_ledger
        host_cache_loaded = client.host_cache_loaded_event
        ready_vram = (client.ready_event or {}).get("vram_allocated_bytes")

    finals = [r["final"] for r in results]
    errors = [f for f in finals if f.get("finish_reason") == "error"]
    total_completion = sum(int(f.get("completion_tokens", 0) or 0) for f in finals)
    ttfts = [float(r["tokens"][0].get("ms", 0.0) or 0.0) for r in results if r["tokens"]]
    gaps = [g for r in results for g in _token_gaps_ms(r["tokens"])]
    per_session_tok_s = [float((f.get("timings") or {}).get("decode_tok_s", 0.0) or 0.0) for f in finals]

    telem = aggregate_finals(
        finals,
        anon_huge_pages_kb=thp_kb,
        proc_io=proc_io,
        host_cache_loaded=host_cache_loaded,
        ready_vram_allocated_bytes=int(ready_vram) if ready_vram is not None else None,
    )
    gates = evaluate_telemetry_gates(
        telem,
        check_thp=not args.fake_backend,
        max_stall_ms=float(args.max_stall_ms),
        require_zero_ssd_expert_bytes=True,
        require_zero_offline_picks=True,
        require_engram_nvme_bytes=bool(args.engram_file and not args.fake_backend),
        require_zero_vram_growth=True,
    )
    if errors:
        gates["checks"]["zero_errors"] = False
        gates["failures"].append(f"{len(errors)} requests ended with error")
        gates["passed"] = False
    else:
        gates["checks"]["zero_errors"] = True

    return {
        "passed": gates["passed"],
        "metrics": {
            "via": "engine",
            "profile": args.profile,
            "sessions": sessions,
            "requests": num_requests,
            "context_length": context_length,
            "prompt_len": prompt_len,
            "decode_tokens": decode_tokens,
            "wall_s": wall_s,
            "agg_tok_s": total_completion / wall_s,
            "per_session_tok_s_mean": float(np.mean(per_session_tok_s)) if per_session_tok_s else 0.0,
            "ttft_ms_p50": _percentile(ttfts, 50.0),
            "ttft_ms_p95": _percentile(ttfts, 95.0),
            "gap_ms_p50": _percentile(gaps, 50.0),
            "gap_ms_p95": _percentile(gaps, 95.0),
            "telemetry": telem,
        },
        "gates": gates,
        "memory_ledger": memory_ledger,
    }


def _run_via_server(
    args: argparse.Namespace,
    sessions: int,
    num_requests: int,
    prompt_len: int,
    decode_tokens: int,
    context_length: int | None,
) -> dict[str, Any]:
    extra = [f"sessions={sessions}"]
    if context_length is not None:
        extra.append(f"context_length={context_length}")
    opts = engine_options_from_args(args, extra_sets=extra)
    server_bin = find_binary("amiom-server", args.server)
    prompt_text = "A" * max(4, prompt_len)

    with ManagedServer(server_bin=server_bin, engine_opts=opts) as srv:
        cli = ServerClient(srv.base_url, timeout_s=float(args.timeout))
        _, _, models = cli.models()
        model_id = (models.get("data") or [{"id": "deepseek-v4.1-flash"}])[0]["id"]

        def _one(idx: int) -> tuple[int, float, int, float | None, list[float]]:
            chunk_times: list[float] = []

            def _on_chunk(ev: dict[str, Any]) -> None:
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        chunk_times.append(time.monotonic())

            t_req = time.monotonic()
            st, _, events = cli.chat_completions(
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": f"[{idx}] {prompt_text}"}],
                    "max_tokens": decode_tokens,
                    "temperature": 0.0,
                    "stream_options": {"include_usage": True},
                },
                stream=True,
                on_event=_on_chunk,
            )
            dt_ms = (time.monotonic() - t_req) * 1000.0
            comp = 0
            if isinstance(events, list):
                for ev in reversed(events):
                    usage = ev.get("usage") if isinstance(ev, dict) else None
                    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                        comp = int(usage["completion_tokens"])
                        break
            if comp == 0:
                comp = len(chunk_times)
            ttft_ms = (chunk_times[0] - t_req) * 1000.0 if chunk_times else None
            gaps_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
            return st, dt_ms, comp, ttft_ms, gaps_ms

        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=max(1, num_requests)) as pool:
            res = list(pool.map(_one, range(num_requests)))
        wall_s = max(1e-6, time.monotonic() - t0)

    bad = [r for r in res if r[0] != 200]
    total_tokens = sum(r[2] for r in res)
    latencies = [r[1] for r in res]
    ttfts = [r[3] for r in res if r[3] is not None]
    gaps = [g for r in res for g in r[4]]
    per_session_tok_s = [r[2] / max(1e-6, r[1] / 1000.0) for r in res]
    passed = len(bad) == 0
    return {
        "passed": passed,
        "metrics": {
            "via": "server",
            "profile": args.profile,
            "sessions": sessions,
            "requests": num_requests,
            "context_length": context_length,
            "prompt_len": prompt_len,
            "decode_tokens": decode_tokens,
            "wall_s": wall_s,
            "agg_tok_s": total_tokens / wall_s,
            "per_session_tok_s_mean": float(np.mean(per_session_tok_s)) if per_session_tok_s else 0.0,
            "ttft_ms_p50": _percentile(ttfts, 50.0),
            "ttft_ms_p95": _percentile(ttfts, 95.0),
            "gap_ms_p50": _percentile(gaps, 50.0),
            "gap_ms_p95": _percentile(gaps, 95.0),
            "latency_ms_p50": _percentile(latencies, 50.0),
            "latency_ms_p95": _percentile(latencies, 95.0),
        },
        "gates": {
            "passed": passed,
            "checks": {"all_http_200": passed},
            "failures": [] if passed else [f"{len(bad)} HTTP requests failed"],
        },
    }
