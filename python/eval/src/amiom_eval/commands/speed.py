# SPDX-License-Identifier: Apache-2.0
"""`speed` and `batch-speed` subcommands for EXP-PERF-SWEEP throughput & TTFT benchmarking."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from amiom_eval.cli import engine_options_from_args
from amiom_eval.client import EngineClient
from amiom_eval.telemetry import aggregate_finals, evaluate_telemetry_gates


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def _synthetic_tokens(length: int, salt: int = 0) -> list[int]:
    n = max(2, length)
    return [0] + [65 + ((i + salt) % 26) for i in range(n - 1)]


def _split_reasoning_visible(tokens: list[dict[str, Any]]) -> tuple[int, int]:
    """Count tokens before/including `</think>` (reasoning) vs after (visible)."""
    in_reasoning = False
    reasoning = 0
    visible = 0
    for t in tokens:
        txt = str(t.get("text") or "")
        if "<think>" in txt:
            in_reasoning = True
            reasoning += 1
        elif "</think>" in txt:
            reasoning += 1
            in_reasoning = False
        elif in_reasoning:
            reasoning += 1
        else:
            visible += 1
    return reasoning, visible


def _gaps_ms(tokens: list[dict[str, Any]]) -> list[float]:
    return [float(t.get("ms", 0.0) or 0.0) for t in tokens[1:]] if len(tokens) > 1 else []


def _pct(vals: list[float], q: float) -> float:
    return float(np.percentile(vals, q)) if vals else 0.0


def run_speed(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    prompt_lens = _parse_int_list(args.prompt_lens)
    decode_tokens = max(1, int(args.decode_tokens))
    warmup = max(0, int(args.warmup))
    reps = max(1, int(args.reps))

    opts = engine_options_from_args(args)
    points: list[dict[str, Any]] = []
    all_finals: list[dict[str, Any]] = []

    with EngineClient(opts) as client:
        for plen in prompt_lens:
            for w in range(warmup):
                client.generate(
                    req_id=f"warm_{plen}_{w}",
                    tokens=_synthetic_tokens(plen, w),
                    max_tokens=min(4, decode_tokens),
                    temperature=0.0,
                )

            prefill_rates: list[float] = []
            decode_rates: list[float] = []
            gaps: list[float] = []
            reasoning_total = visible_total = 0
            rep_finals: list[dict[str, Any]] = []

            for r in range(reps):
                res = client.generate(
                    req_id=f"speed_{plen}_{r}",
                    tokens=_synthetic_tokens(plen, 100 + r),
                    max_tokens=decode_tokens,
                    temperature=0.0,
                )
                fin = res["final"]
                rep_finals.append(fin)
                all_finals.append(fin)
                timings = fin.get("timings") or {}
                prefill_rates.append(float(timings.get("prefill_tok_s", 0.0) or 0.0))
                decode_rates.append(float(timings.get("decode_tok_s", 0.0) or 0.0))
                gaps.extend(_gaps_ms(res["tokens"]))
                reas, vis = _split_reasoning_visible(res["tokens"])
                reasoning_total += reas
                visible_total += vis

            pt_telem = aggregate_finals(rep_finals)
            points.append(
                {
                    "prompt_len": plen,
                    "reps": reps,
                    "decode_tokens": decode_tokens,
                    "prefill_tok_s_median": _pct(prefill_rates, 50.0),
                    "decode_tok_s_median": _pct(decode_rates, 50.0),
                    "gap_ms_p50": _pct(gaps, 50.0),
                    "gap_ms_p95": _pct(gaps, 95.0),
                    "reasoning_tokens": reasoning_total,
                    "visible_tokens": visible_total,
                    "telemetry": pt_telem,
                }
            )
        thp_kb, proc_io = client.sample_proc()
        memory_ledger = client.memory_ledger

    overall_telem = aggregate_finals(all_finals, anon_huge_pages_kb=thp_kb, proc_io=proc_io)
    gates = evaluate_telemetry_gates(
        overall_telem,
        check_thp=not args.fake_backend,
        max_stall_ms=float(args.max_stall_ms),
        require_zero_ssd_expert_bytes=True,
    )
    errors = sum(1 for f in all_finals if f.get("finish_reason") == "error")
    gates["checks"]["zero_errors"] = errors == 0
    if errors > 0:
        gates["failures"].append(f"{errors} speed requests ended with finish_reason=error")
        gates["passed"] = False
    return {
        "passed": gates["passed"],
        "metrics": {
            "points": points,
            "telemetry": overall_telem,
        },
        "gates": gates,
        "memory_ledger": memory_ledger,
    }


def run_batch_speed(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    concurrencies = _parse_int_list(args.concurrencies)
    max_c = max(concurrencies) if concurrencies else 1
    prompt_len = max(2, int(args.prompt_len))
    decode_tokens = max(1, int(args.decode_tokens))

    opts = engine_options_from_args(args, extra_sets=[f"sessions={max_c}"])
    points: list[dict[str, Any]] = []
    all_finals: list[dict[str, Any]] = []

    with EngineClient(opts) as client:
        for c in concurrencies:
            t0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=c) as pool:
                futs = [
                    pool.submit(
                        client.generate,
                        req_id=f"bs_c{c}_{i}",
                        tokens=_synthetic_tokens(prompt_len, c * 100 + i),
                        max_tokens=decode_tokens,
                        temperature=0.0,
                    )
                    for i in range(c)
                ]
                results = [f.result() for f in futs]
            wall_s = max(1e-6, time.monotonic() - t0)
            finals = [r["final"] for r in results]
            all_finals.extend(finals)
            total_comp = sum(int(f.get("completion_tokens", 0) or 0) for f in finals)
            ttfts = [float(r["tokens"][0].get("ms", 0.0) or 0.0) for r in results if r["tokens"]]
            gaps = [g for r in results for g in _gaps_ms(r["tokens"])]
            pt_telem = aggregate_finals(finals)
            points.append(
                {
                    "concurrency": c,
                    "prompt_len": prompt_len,
                    "decode_tokens": decode_tokens,
                    "wall_s": wall_s,
                    "agg_tok_s": total_comp / wall_s,
                    "per_session_tok_s": (total_comp / wall_s) / c,
                    "ttft_ms_p50": _pct(ttfts, 50.0),
                    "ttft_ms_p95": _pct(ttfts, 95.0),
                    "gap_ms_p50": _pct(gaps, 50.0),
                    "gap_ms_p95": _pct(gaps, 95.0),
                    "dspark_gate_reason": pt_telem["dspark"]["gate_reason"],
                    "telemetry": pt_telem,
                }
            )
        thp_kb, proc_io = client.sample_proc()
        memory_ledger = client.memory_ledger

    overall_telem = aggregate_finals(all_finals, anon_huge_pages_kb=thp_kb, proc_io=proc_io)
    gates = evaluate_telemetry_gates(
        overall_telem,
        check_thp=not args.fake_backend,
        max_stall_ms=float(args.max_stall_ms),
        require_zero_ssd_expert_bytes=True,
    )
    errors = sum(1 for f in all_finals if f.get("finish_reason") == "error")
    gates["checks"]["zero_errors"] = errors == 0
    if errors > 0:
        gates["failures"].append(f"{errors} speed requests ended with finish_reason=error")
        gates["passed"] = False
    return {
        "passed": gates["passed"],
        "metrics": {
            "points": points,
            "telemetry": overall_telem,
        },
        "gates": gates,
        "memory_ledger": memory_ledger,
    }
