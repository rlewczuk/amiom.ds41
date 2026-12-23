# SPDX-License-Identifier: Apache-2.0
"""`llama-parity` and `ced` subcommands."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from amiom_eval.cli import engine_options_from_args
from amiom_eval.client import EngineClient
from amiom_eval.commands.quality import evaluate_quality_gates, load_ids_json, rows_by_pos, score_segments
from amiom_eval.metrics import compare
from amiom_eval.rows import read_rows, write_rows
from amiom_eval.telemetry import aggregate_finals


def _quant_audit(config_event: dict[str, Any] | None) -> dict[str, Any]:
    cfg = (config_event or {}).get("config") or {}
    return {k: v for k, v in cfg.items() if any(tok in k for tok in ("kv.", "quant", "model", "drafter", "prefill."))}


def run_llama_parity(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    segments = load_ids_json(args.ids)
    ref_rows = read_rows(args.ref_tsv)

    # 1. Default compact KV pass
    opts_compact = engine_options_from_args(args)
    with EngineClient(opts_compact) as client:
        compact_rows, compact_finals = score_segments(client, segments)
        compact_audit = _quant_audit(client.config_event)
        thp_kb, proc_io = client.sample_proc()
        memory_ledger = client.memory_ledger

    write_rows(out_dir / "compact.tsv", compact_rows)
    compact_comp = compare(ref_rows, rows_by_pos(compact_rows))
    checks, failures = evaluate_quality_gates(
        compact_comp, max_kl=args.max_kl, min_conf_top1=args.min_conf_top1, prefix="compact_"
    )

    metrics: dict[str, Any] = {
        "compact_kv": compact_comp,
        "quant_audit": compact_audit,
        "telemetry": aggregate_finals(compact_finals, anon_huge_pages_kb=thp_kb, proc_io=proc_io),
    }

    # 2. Optional BF16 KV debug pass
    if args.bf16_kv_check:
        opts_bf16 = engine_options_from_args(args, extra_sets=["kv.format=bf16_debug"])
        with EngineClient(opts_bf16) as client_bf16:
            bf16_rows, _ = score_segments(client_bf16, segments)
            metrics["bf16_quant_audit"] = _quant_audit(client_bf16.config_event)
        write_rows(out_dir / "bf16.tsv", bf16_rows)
        bf16_comp = compare(ref_rows, rows_by_pos(bf16_rows))
        metrics["bf16_kv"] = bf16_comp
        c_bf16, f_bf16 = evaluate_quality_gates(bf16_comp, max_kl=args.max_bf16_kl, prefix="bf16_")
        checks.update(c_bf16)
        failures.extend(f_bf16)

    # 3. Optional full ~5K 1214 Teacher pass (logged for reference)
    if args.teacher_ids and args.teacher_tsv:
        teacher_segs = load_ids_json(args.teacher_ids)
        teacher_ref = read_rows(args.teacher_tsv)
        with EngineClient(opts_compact) as client_t:
            t_rows, _ = score_segments(client_t, teacher_segs)
        metrics["teacher_1214"] = compare(teacher_ref, rows_by_pos(t_rows))

    passed = len(failures) == 0
    return {
        "passed": passed,
        "metrics": metrics,
        "gates": {"passed": passed, "checks": checks, "failures": failures},
        "memory_ledger": memory_ledger,
    }


def _score_ms(finals: list[dict[str, Any]]) -> float:
    return sum(float((f.get("timings") or {}).get("score_ms", 0.0) or 0.0) for f in finals)


def _prefill_ms(finals: list[dict[str, Any]]) -> float:
    return sum(float((f.get("timings") or {}).get("prefill_ms", 0.0) or 0.0) for f in finals)


def _run_ced_arm(
    opts: Any,
    segments: dict[str, list[int]],
    *,
    use_prefix_prefill: bool,
    tail_n: int = 64,
    greedy_tokens: int = 16,
) -> tuple[dict[str, list[Any]], list[dict[str, Any]], float, dict[str, list[int]], dict[str, Any] | None]:
    greedy_out: dict[str, list[int]] = {}
    prefill_finals: list[dict[str, Any]] = []
    with EngineClient(opts) as client:
        if use_prefix_prefill:
            rows_out: dict[str, list[Any]] = {}
            score_finals: list[dict[str, Any]] = []
            for idx, (name, ids) in enumerate(segments.items()):
                prefix_len = max(1, len(ids) - 1 - tail_n)
                gen = client.generate(
                    req_id=f"ced_greedy_{idx}",
                    tokens=ids[:prefix_len],
                    max_tokens=greedy_tokens,
                    temperature=0.0,
                    cache={"history_end": prefix_len},
                )
                prefill_finals.append(gen["final"])
                greedy_out[name] = [int(t["token"]) for t in gen.get("tokens") or []]
                res = client.score(req_id=f"ced_score_{idx}", tokens=ids, start=prefix_len)
                score_finals.append(res["final"])
                rows_out[name] = [r for r in res["rows"] if r.pos >= prefix_len]
            rows = rows_out
            ms = _prefill_ms(prefill_finals) or _score_ms(score_finals)
        else:
            rows, score_finals = score_segments(client, segments)
            ms = _score_ms(score_finals)
        ledger = client.memory_ledger
    return rows, score_finals, ms, greedy_out, ledger


def run_ced(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    if args.ids:
        segments = load_ids_json(args.ids)
    else:
        n = max(4, int(args.prompt_len))
        segments = {"ced_prompt": [0] + [65 + (i % 26) for i in range(n - 1)]}

    exact_keep = int(args.exact_keep)
    opt_in_keep = int(args.opt_in_keep)
    use_prefix_prefill = any(len(ids) > exact_keep for ids in segments.values())

    # 1. Full 40-layer control
    opts_full = engine_options_from_args(args, extra_sets=["prefill.layer_skip=false"])
    full_rows, _, full_ms, full_greedy, memory_ledger = _run_ced_arm(
        opts_full, segments, use_prefix_prefill=use_prefix_prefill
    )

    # 2. Exact CED (default keep_tokens=2560)
    opts_exact = engine_options_from_args(args, extra_sets=["prefill.layer_skip=true"])
    opts_exact.prefill_keep_tokens = exact_keep
    exact_rows, _, exact_ms, exact_greedy, _ = _run_ced_arm(
        opts_exact, segments, use_prefix_prefill=use_prefix_prefill
    )

    # 3. Opt-in CED (default keep_tokens=140)
    opts_opt = engine_options_from_args(args, extra_sets=["prefill.layer_skip=true"])
    opts_opt.prefill_keep_tokens = opt_in_keep
    opt_rows, _, opt_ms, opt_greedy, _ = _run_ced_arm(
        opts_opt, segments, use_prefix_prefill=use_prefix_prefill
    )

    full_map = rows_by_pos(full_rows)
    exact_comp = compare(full_map, rows_by_pos(exact_rows))
    opt_comp = compare(full_map, rows_by_pos(opt_rows))

    speedup_140 = (full_ms / opt_ms) if opt_ms > 0 else 1.0
    checks, failures = evaluate_quality_gates(exact_comp, max_kl=args.max_exact_kl, prefix="exact_")
    greedy_match = (exact_greedy == full_greedy) if use_prefix_prefill else True
    if use_prefix_prefill:
        checks["exact_greedy_match"] = greedy_match
        if not greedy_match:
            failures.append(f"exact CED greedy mismatch: exact={exact_greedy} != full={full_greedy}")
    passed = len(failures) == 0

    return {
        "passed": passed,
        "metrics": {
            "exact_keep_tokens": exact_keep,
            "opt_in_keep_tokens": opt_in_keep,
            "use_prefix_prefill": use_prefix_prefill,
            "exact_vs_full": exact_comp,
            "opt_in_vs_full": opt_comp,
            "exact_greedy_match": greedy_match,
            "opt_in_greedy_match": (opt_greedy == full_greedy) if use_prefix_prefill else True,
            "full_score_ms": full_ms,
            "exact_score_ms": exact_ms,
            "opt_in_score_ms": opt_ms,
            "opt_in_speedup": speedup_140,
        },
        "gates": {"passed": passed, "checks": checks, "failures": failures},
        "memory_ledger": memory_ledger,
    }
