# SPDX-License-Identifier: Apache-2.0
"""`quality` subcommand and shared token-set scoring helpers."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from amiom_eval.cli import engine_options_from_args
from amiom_eval.client import EngineClient, EngineError
from amiom_eval.metrics import compare
from amiom_eval.rows import Row, read_rows, write_rows
from amiom_eval.telemetry import aggregate_finals


def load_ids_json(path: Path | str) -> dict[str, list[int]]:
    """Load `set.ids.json` or `coding-256k.ids.json` into `{segment_name: [token_id, ...]}`."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "segments" in raw and isinstance(raw["segments"], list):
            out: dict[str, list[int]] = {}
            for item in raw["segments"]:
                name = str(item["name"])
                ids = item.get("ids") or item.get("tokens") or []
                out[name] = [int(t) for t in ids]
            return out
        return {str(k): [int(t) for t in v] for k, v in raw.items() if isinstance(v, list)}
    if isinstance(raw, list):
        return {"seg0": [int(t) for t in raw]}
    raise ValueError(f"Unsupported token IDs JSON format in {path}")


def score_segments(
    client: EngineClient,
    segments: Mapping[str, Sequence[int]],
    *,
    last_n: int | None = None,
    prefix_prefill: bool = False,
) -> tuple[dict[str, list[Row]], list[dict[str, Any]]]:
    """Score every segment via Protocol 6 `score` (with optional `--last N` and `--prefix-prefill`)."""
    out: dict[str, list[Row]] = {}
    finals: list[dict[str, Any]] = []
    for idx, (name, ids) in enumerate(segments.items()):
        total_positions = max(0, len(ids) - 1)
        keep_from = max(0, total_positions - last_n) if last_n is not None else 0
        start = keep_from if prefix_prefill else 0
        if start > 0:
            # Warm the Prompt Cache up to `start` so Protocol 6 score.start restores the prefix.
            pref = client.generate(
                req_id=f"prefix_{idx}",
                tokens=ids[:start],
                max_tokens=1,
                temperature=0.0,
                cache={"history_end": start},
            )
            if pref["final"].get("finish_reason") == "error":
                raise EngineError(f"prefix prefill {name!r} failed: finish_reason=error ({pref['final'].get('error')})")
        res = client.score(req_id=f"score_{idx}", tokens=ids, start=start)
        if res["final"].get("finish_reason") == "error":
            raise EngineError(f"score segment {name!r} failed: finish_reason=error ({res['final'].get('error')})")
        finals.append(res["final"])
        rows = [r for r in res["rows"] if r.pos >= keep_from]
        out[name] = rows
    return out, finals


def rows_by_pos(segments: Mapping[str, Sequence[Row]]) -> dict[str, dict[int, Row]]:
    return {name: {r.pos: r for r in rows} for name, rows in segments.items()}


def evaluate_quality_gates(
    comp: dict[str, dict[str, Any]],
    *,
    max_kl: float | None = None,
    min_conf_top1: float | None = None,
    prefix: str = "",
) -> tuple[dict[str, bool], list[str]]:
    checks: dict[str, bool] = {}
    failures: list[str] = []
    all_m = comp.get("all") or {}
    positions = int(all_m.get("positions", 0) or 0)
    kl = all_m.get("kl")
    top1_conf = all_m.get("top1_confident")

    ok_pos = positions > 0
    checks[f"{prefix}non_empty_positions"] = ok_pos
    if not ok_pos:
        failures.append(f"{prefix}positions=0 (no scored positions)")

    if max_kl is not None:
        ok = ok_pos and kl is not None and math.isfinite(kl) and float(kl) <= max_kl
        checks[f"{prefix}max_kl"] = ok
        if not ok:
            failures.append(f"{prefix}kl={kl} > max_kl={max_kl}")
    if min_conf_top1 is not None:
        ok = ok_pos and top1_conf is not None and math.isfinite(top1_conf) and float(top1_conf) >= min_conf_top1
        checks[f"{prefix}min_conf_top1"] = ok
        if not ok:
            failures.append(f"{prefix}top1_confident={top1_conf} < min_conf_top1={min_conf_top1}")
    return checks, failures


def run_quality(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    segments = load_ids_json(args.ids)
    keep: dict[str, range] | None = None
    if args.last is not None:
        keep = {name: range(max(0, len(ids) - 1 - args.last), max(0, len(ids) - 1)) for name, ids in segments.items()}
    teacher = read_rows(args.teacher, keep=keep)

    opts = engine_options_from_args(args)
    with EngineClient(opts) as client:
        run_rows, finals = score_segments(client, segments, last_n=args.last, prefix_prefill=bool(args.prefix_prefill))
        thp_kb, proc_io = client.sample_proc()
        memory_ledger = client.memory_ledger

    run_tsv = out_dir / "run.tsv"
    write_rows(run_tsv, run_rows)
    comp = compare(teacher, rows_by_pos(run_rows))
    telem = aggregate_finals(finals, anon_huge_pages_kb=thp_kb, proc_io=proc_io)

    checks, failures = evaluate_quality_gates(comp, max_kl=args.max_kl, min_conf_top1=args.min_conf_top1)
    passed = len(failures) == 0
    return {
        "passed": passed,
        "metrics": {
            "compare": comp,
            "telemetry": telem,
            "run_tsv": str(run_tsv),
        },
        "gates": {"passed": passed, "checks": checks, "failures": failures},
        "memory_ledger": memory_ledger,
    }
