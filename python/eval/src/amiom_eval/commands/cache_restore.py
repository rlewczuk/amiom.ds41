# SPDX-License-Identifier: Apache-2.0
"""`cache-restore` subcommand: Prompt Cache host/SSD tier restore, staging, and parity verification."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from amiom_eval.cli import engine_options_from_args
from amiom_eval.client import EngineClient, find_binary
from amiom_eval.http_client import ManagedServer, ServerClient


def _build_prefix_tokens(length: int) -> list[int]:
    n = max(4, length)
    return [0] + [65 + (i % 26) for i in range(n - 1)]


def _extract_tokens(res: dict[str, Any]) -> list[int]:
    return [int(t["token"]) for t in res.get("tokens") or []]


def _extract_staging_bytes(memory_ledger: dict[str, Any] | None, cstats: dict[str, Any]) -> int | None:
    if isinstance(memory_ledger, dict):
        for entry in memory_ledger.get("entries") or []:
            if isinstance(entry, dict) and entry.get("name") == "promotion_staging":
                val = entry.get("bytes")
                if val is not None:
                    return int(val)
    if "peak_staging_bytes" in cstats and cstats["peak_staging_bytes"] is not None:
        return int(cstats["peak_staging_bytes"])
    return None


def run_cache_restore(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    prefix_len = max(4, int(args.prefix_tokens))
    decode_tokens = max(1, int(args.decode_tokens))
    if args.via == "server":
        return _run_server_cache_restore(args, prefix_len, decode_tokens)
    return _run_engine_cache_restore(args, out_dir, prefix_len, decode_tokens)


def _run_engine_cache_restore(
    args: argparse.Namespace,
    out_dir: Path,
    prefix_len: int,
    decode_tokens: int,
) -> dict[str, Any]:
    prefix = _build_prefix_tokens(prefix_len)
    full_prompt = prefix + [97, 98, 99]

    default_sets: list[str] = []
    if args.fake_backend:
        default_sets.append("prompt_cache.host.mib=64")
    ssd_dir: Path | None = None
    if args.check_ssd_restart:
        ssd_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "ssd_cache")
        ssd_dir.mkdir(parents=True, exist_ok=True)
        ssd_dirs_json = json.dumps([{"path": str(ssd_dir), "max_gib": 16}], separators=(",", ":"))
        default_sets.append(f"prompt_cache.ssd.dirs={ssd_dirs_json}")

    opts = engine_options_from_args(args, default_sets=default_sets)

    # Pass 1: Cold prefill (also warms host tier) + immediate host-tier restore
    with EngineClient(opts) as client:
        t0 = time.monotonic()
        cold = client.generate(
            req_id="cold",
            tokens=full_prompt,
            max_tokens=decode_tokens,
            temperature=0.0,
            cache={"entry": "eval-prefix", "history_end": len(prefix)},
        )
        cold_ms = (time.monotonic() - t0) * 1000.0
        cold_tokens = _extract_tokens(cold)

        t1 = time.monotonic()
        warm = client.generate(
            req_id="warm_host",
            tokens=full_prompt,
            max_tokens=decode_tokens,
            temperature=0.0,
            cache={"entry": "eval-prefix"},
        )
        host_restore_ms = (time.monotonic() - t1) * 1000.0
        warm_tokens = _extract_tokens(warm)

        cstats = client.cache_stats(req_id="cstats")["final"].get("result") or {}
        memory_ledger = client.memory_ledger

    cold_ok = cold["final"].get("finish_reason") != "error" and len(cold_tokens) > 0
    warm_ok = warm["final"].get("finish_reason") != "error"
    parity_host = cold_ok and warm_ok and (cold_tokens == warm_tokens)
    ssd_restore_ms: float | None = None
    parity_ssd = True
    ssd_cached_tokens = 0
    ssd_ok = True

    # Optional Pass 2: Fresh engine restart to verify SSD Tier restore
    if args.check_ssd_restart:
        with EngineClient(opts) as client2:
            t2 = time.monotonic()
            warm_ssd = client2.generate(
                req_id="warm_ssd",
                tokens=full_prompt,
                max_tokens=decode_tokens,
                temperature=0.0,
                cache={"entry": "eval-prefix"},
            )
            ssd_restore_ms = (time.monotonic() - t2) * 1000.0
            ssd_tokens = _extract_tokens(warm_ssd)
            ssd_ok = warm_ssd["final"].get("finish_reason") != "error"
            parity_ssd = cold_ok and ssd_ok and (cold_tokens == ssd_tokens)
            ssd_cached_tokens = int(warm_ssd["final"].get("cached_tokens", 0) or 0)

    peak_staging_bytes = _extract_staging_bytes(memory_ledger, cstats)
    parity_match = parity_host and parity_ssd
    failures: list[str] = []
    if not cold_ok:
        failures.append(f"cold prefill failed: finish_reason={cold['final'].get('finish_reason')}, tokens={len(cold_tokens)}")
    if not warm_ok:
        failures.append(f"host restore failed: finish_reason={warm['final'].get('finish_reason')}")
    elif not parity_host:
        failures.append(f"host restore token mismatch: {warm_tokens} != {cold_tokens}")
    if args.check_ssd_restart:
        if not ssd_ok:
            failures.append("ssd restore request ended with error")
        elif not parity_ssd:
            failures.append("ssd restore token mismatch vs cold prefill")

    checks = {"host_restore_parity": parity_host}
    if args.check_ssd_restart:
        checks["ssd_restore_parity"] = parity_ssd

    return {
        "passed": len(failures) == 0,
        "metrics": {
            "via": "engine",
            "prefix_tokens": prefix_len,
            "cold_ms": cold_ms,
            "host_restore_ms": host_restore_ms,
            "host_cached_tokens": int(warm["final"].get("cached_tokens", 0) or 0),
            "ssd_restore_ms": ssd_restore_ms,
            "ssd_cached_tokens": ssd_cached_tokens,
            "peak_staging_bytes": peak_staging_bytes,
            "parity_match": parity_match,
            "cache_stats": cstats,
        },
        "gates": {"passed": len(failures) == 0, "checks": checks, "failures": failures},
        "memory_ledger": memory_ledger,
    }


def _run_server_cache_restore(args: argparse.Namespace, prefix_len: int, decode_tokens: int) -> dict[str, Any]:
    default_sets = ["prompt_cache.host.mib=64"] if args.fake_backend else []
    opts = engine_options_from_args(args, default_sets=default_sets)
    server_bin = find_binary("amiom-server", args.server)
    shared_prefix = "Prefix " + ("hello " * max(4, prefix_len // 2))

    with ManagedServer(server_bin=server_bin, engine_opts=opts) as srv:
        cli = ServerClient(srv.base_url, timeout_s=float(args.timeout))
        _, _, models = cli.models()
        model_id = (models.get("data") or [{"id": "deepseek-v4.1-flash"}])[0]["id"]
        headers = {"X-Ttiom-Cache-Entry": "eval-http-entry"}

        t0 = time.monotonic()
        st1, _, r1 = cli.chat_completions(
            {
                "model": model_id,
                "messages": [{"role": "user", "content": shared_prefix + "question 1"}],
                "max_tokens": decode_tokens,
                "temperature": 0.0,
            },
            stream=False,
            headers=headers,
        )
        cold_ms = (time.monotonic() - t0) * 1000.0

        t1 = time.monotonic()
        st2, _, r2 = cli.chat_completions(
            {
                "model": model_id,
                "messages": [{"role": "user", "content": shared_prefix + "question 1"}],
                "max_tokens": decode_tokens,
                "temperature": 0.0,
            },
            stream=False,
            headers=headers,
        )
        warm_ms = (time.monotonic() - t1) * 1000.0

        st_list, _, cache_list = cli.cache_list()

    text1 = (((r1.get("choices") or [{}])[0].get("message") or {}).get("content")) if isinstance(r1, dict) else None
    text2 = (((r2.get("choices") or [{}])[0].get("message") or {}).get("content")) if isinstance(r2, dict) else None
    parity_match = st1 == 200 and st2 == 200 and text1 == text2
    cache_ok = st_list == 200

    failures: list[str] = []
    if st1 != 200 or st2 != 200:
        failures.append(f"chat status failed: st1={st1}, st2={st2}")
    if not parity_match:
        failures.append("server cache-restore output mismatch")
    if not cache_ok:
        failures.append(f"/v1/ttiom/cache returned HTTP {st_list}")

    return {
        "passed": len(failures) == 0,
        "metrics": {
            "via": "server",
            "prefix_tokens": prefix_len,
            "cold_ms": cold_ms,
            "host_restore_ms": warm_ms,
            "parity_match": parity_match,
            "cache_list": cache_list,
        },
        "gates": {
            "passed": len(failures) == 0,
            "checks": {"http_parity": parity_match, "cache_api": cache_ok},
            "failures": failures,
        },
    }
