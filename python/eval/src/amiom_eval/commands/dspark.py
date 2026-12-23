# SPDX-License-Identifier: Apache-2.0
"""`dspark` subcommand: greedy & seeded stochastic parity, GBNF trim check, and C1..C16 gating sweep."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from amiom_eval.cli import engine_options_from_args
from amiom_eval.client import EngineClient
from amiom_eval.telemetry import aggregate_finals

SIMPLE_JSON_GRAMMAR = 'root ::= "{" "\\"ok\\"" ":" ("true" | "false") "}"\n'


def evaluate_dspark_parity(
    *,
    greedy_on: list[int],
    greedy_off: list[int],
    stoch_on: list[int],
    stoch_off: list[int],
) -> dict[str, Any]:
    greedy_non_empty = len(greedy_on) > 0 and len(greedy_off) > 0
    stoch_non_empty = len(stoch_on) > 0 and len(stoch_off) > 0
    greedy_match = greedy_non_empty and (greedy_on == greedy_off)
    stoch_match = stoch_non_empty and (stoch_on == stoch_off)
    bit_identical = greedy_match and stoch_match
    failures: list[str] = []
    if not greedy_non_empty:
        failures.append(f"DSpark greedy produced empty tokens: on={greedy_on}, off={greedy_off}")
    elif not greedy_match:
        failures.append(f"DSpark greedy token mismatch: on={greedy_on} != off={greedy_off}")
    if not stoch_non_empty:
        failures.append(f"DSpark stochastic produced empty tokens: on={stoch_on}, off={stoch_off}")
    elif not stoch_match:
        failures.append(f"DSpark stochastic token mismatch: on={stoch_on} != off={stoch_off}")
    return {
        "passed": bit_identical,
        "bit_identical": bit_identical,
        "greedy_match": greedy_match,
        "stochastic_match": stoch_match,
        "failures": failures,
    }


def _extract_token_ids(gen_res: dict[str, Any]) -> list[int]:
    return [int(t["token"]) for t in gen_res.get("tokens") or []]


def _run_concurrent_batch(client: EngineClient, concurrency: int, prompt: str, max_tokens: int, prefix: str) -> dict[str, Any]:
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [
            pool.submit(
                client.generate,
                req_id=f"{prefix}_c{concurrency}_{i}",
                text=f"{prompt} [{i}]",
                max_tokens=max_tokens,
                temperature=0.0,
            )
            for i in range(concurrency)
        ]
        results = [f.result() for f in futs]
    elapsed = max(1e-6, time.monotonic() - t0)
    finals = [r["final"] for r in results]
    errors = sum(1 for f in finals if f.get("finish_reason") == "error")
    total_tokens = sum(int(f.get("completion_tokens", 0) or 0) for f in finals)
    telem = aggregate_finals(finals)
    return {
        "concurrency": concurrency,
        "elapsed_s": elapsed,
        "total_tokens": total_tokens,
        "agg_tok_s": total_tokens / elapsed,
        "errors": errors,
        "gate_reason": telem["dspark"]["gate_reason"],
        "accepted_tokens": telem["dspark"]["accepted_tokens"],
        "draft_len": telem["dspark"]["draft_len"],
    }


def _caller_set_keys(args: argparse.Namespace) -> set[str]:
    return {kv.partition("=")[0].strip() for kv in (args.sets or [])}


def _card_expert_cache_mib(memory_ledger: dict[str, Any] | None) -> int | None:
    if not isinstance(memory_ledger, dict):
        return None
    vram = memory_ledger.get("vram")
    if not isinstance(vram, dict):
        return None
    raw = vram.get("card_expert_cache")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw < 0:
        return None
    return int(raw) // (1024 * 1024)


def run_dspark(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    concurrencies = [int(x.strip()) for x in str(args.concurrencies).split(",") if x.strip()]
    max_c = max(concurrencies) if concurrencies else 1
    drafter_on = args.drafter if (args.drafter and args.drafter != "off") else "embedded"
    min_p_sets = [f"sampling.min_p={args.min_p}"] if args.min_p is not None else []

    # 1. Dedicated parity runs: deterministic execution + decode-bucket floor (8) + single session.
    parity_on_sets = ["sessions=1", "deterministic_exec=true", "graph.min_decode_bucket=8", *min_p_sets]
    opts_parity_on = engine_options_from_args(args, extra_sets=parity_on_sets)
    opts_parity_on.drafter = drafter_on
    with EngineClient(opts_parity_on) as c_parity_on:
        g_on = c_parity_on.generate(req_id="greedy_on", text=args.prompt, max_tokens=args.max_tokens, temperature=0.0)
        s_on = c_parity_on.generate(
            req_id="stoch_on",
            text=args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
        )
        memory_ledger = c_parity_on.memory_ledger

    parity_off_sets = list(parity_on_sets)
    if not args.fake_backend and "cache.budget_mib" not in _caller_set_keys(args):
        budget_mib = _card_expert_cache_mib(memory_ledger)
        if budget_mib is not None:
            parity_off_sets.append(f"cache.budget_mib={budget_mib}")

    opts_parity_off = engine_options_from_args(args, extra_sets=parity_off_sets)
    opts_parity_off.drafter = "off"
    with EngineClient(opts_parity_off) as c_parity_off:
        g_off = c_parity_off.generate(req_id="greedy_off", text=args.prompt, max_tokens=args.max_tokens, temperature=0.0)
        s_off = c_parity_off.generate(
            req_id="stoch_off",
            text=args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
        )

    # 2. Separate production-settings runs for GBNF/tool check and C1..C16 concurrency gating sweeps.
    sweep_sets = [f"sessions={max_c}", *min_p_sets]
    if "context_length" not in _caller_set_keys(args):
        sweep_sets.append("context_length=8192")
    tool_info: dict[str, Any] = {"skipped": bool(args.skip_tool_check)}
    tool_ok = True
    sweep_on: dict[int, dict[str, Any]] = {}
    sweep_off: dict[int, dict[str, Any]] = {}

    if concurrencies or not args.skip_tool_check:
        opts_sweep_on = engine_options_from_args(args, extra_sets=sweep_sets)
        opts_sweep_on.drafter = drafter_on
        with EngineClient(opts_sweep_on) as c_sweep_on:
            if not args.skip_tool_check:
                tr = c_sweep_on.generate(
                    req_id="tool_trim",
                    text=args.prompt,
                    max_tokens=max(8, args.max_tokens),
                    temperature=0.0,
                    grammar=SIMPLE_JSON_GRAMMAR,
                )
                fin = tr["final"]
                dspark_stats = (fin.get("stats") or {}).get("dspark") or {}
                tool_ok = fin.get("finish_reason") != "error"
                tool_info = {
                    "skipped": False,
                    "finish_reason": fin.get("finish_reason"),
                    "completion_tokens": fin.get("completion_tokens", 0),
                    "accepted_tokens": dspark_stats.get("accepted_tokens", 0),
                    "draft_len": dspark_stats.get("draft_len", 0),
                    "gate_reason": dspark_stats.get("gate_reason", "DisabledByConfig"),
                }
            sweep_on = {
                c: _run_concurrent_batch(c_sweep_on, c, args.prompt, max(4, args.max_tokens), "on")
                for c in concurrencies
            }

    if concurrencies:
        opts_sweep_off = engine_options_from_args(args, extra_sets=sweep_sets)
        opts_sweep_off.drafter = "off"
        with EngineClient(opts_sweep_off) as c_sweep_off:
            sweep_off = {
                c: _run_concurrent_batch(c_sweep_off, c, args.prompt, max(4, args.max_tokens), "off")
                for c in concurrencies
            }

    parity = evaluate_dspark_parity(
        greedy_on=_extract_token_ids(g_on),
        greedy_off=_extract_token_ids(g_off),
        stoch_on=_extract_token_ids(s_on),
        stoch_off=_extract_token_ids(s_off),
    )

    sweep_summary: list[dict[str, Any]] = []
    for c in concurrencies:
        on_m = sweep_on[c]
        off_m = sweep_off[c]
        ratio = (on_m["agg_tok_s"] / off_m["agg_tok_s"]) if off_m["agg_tok_s"] > 0 else 1.0
        sweep_summary.append(
            {
                "concurrency": c,
                "gate_reason": on_m["gate_reason"],
                "on_tok_s": on_m["agg_tok_s"],
                "off_tok_s": off_m["agg_tok_s"],
                "tok_s_ratio": ratio,
                "accepted_tokens": on_m["accepted_tokens"],
                "draft_len": on_m["draft_len"],
            }
        )

    failures = list(parity["failures"])
    req_errors: list[str] = []
    for label, res in (("greedy_on", g_on), ("stoch_on", s_on), ("greedy_off", g_off), ("stoch_off", s_off)):
        if res["final"].get("finish_reason") == "error":
            req_errors.append(f"{label} ended with finish_reason=error")
    for c in concurrencies:
        if sweep_on[c]["errors"] > 0:
            req_errors.append(f"sweep_on c={c} had {sweep_on[c]['errors']} errors")
        if sweep_off[c]["errors"] > 0:
            req_errors.append(f"sweep_off c={c} had {sweep_off[c]['errors']} errors")
    failures.extend(req_errors)
    if not tool_ok:
        failures.append(f"DSpark GBNF Output Constraint check failed: {tool_info}")
    checks = {
        "bit_identical": parity["bit_identical"] and not req_errors,
        "tool_constraint_non_blocking": tool_ok,
        "zero_errors": len(req_errors) == 0,
    }
    passed = len(failures) == 0
    return {
        "passed": passed,
        "metrics": {
            "bit_identical": parity["bit_identical"],
            "greedy_match": parity["greedy_match"],
            "stochastic_match": parity["stochastic_match"],
            "tool_constraint": tool_info,
            "concurrency_sweep": sweep_summary,
        },
        "gates": {"passed": passed, "checks": checks, "failures": failures},
        "memory_ledger": memory_ledger,
    }
