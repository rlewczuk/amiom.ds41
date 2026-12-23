# SPDX-License-Identifier: Apache-2.0
"""Structured JSON (summary.json) and Markdown (report.md) artifact writer."""

from __future__ import annotations

import datetime
import json
import math
import os
import secrets
from pathlib import Path
from typing import Any

import numpy as np


def resolve_out_dir(out: Path | str | None, command: str) -> Path:
    """Resolve and create the output directory (`--out` or `$AMIOM_DATA_DIR/eval/<ts>-<cmd>-<hex>`)."""
    if out is not None:
        path = Path(out)
        path.mkdir(parents=True, exist_ok=True)
        return path
    base = Path(os.environ["AMIOM_DATA_DIR"]) / "eval" if os.environ.get("AMIOM_DATA_DIR") else Path.cwd() / "eval-out"
    ts = datetime.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    path = base / f"{ts}-{command}-{secrets.token_hex(3)}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_json(obj: Any) -> Any:
    """Convert numpy scalars, Paths, and non-finite floats into strict JSON-serializable values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return sanitize_json(obj.item())
    if isinstance(obj, np.ndarray):
        return [sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_json(v) for v in obj]
    return str(obj)


def _fmt_val(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (dict, list)):
        s = json.dumps(sanitize_json(v), separators=(",", ":"))
        return s if len(s) <= 100 else s[:97] + "..."
    return str(v)


def render_markdown(summary: dict[str, Any]) -> str:
    """Render a concise Markdown summary report from a `summary.json` dict."""
    cmd = summary.get("command", "eval")
    passed = bool(summary.get("passed", False))
    status = "PASS" if passed else "FAIL"
    lines: list[str] = [
        f"# amiom-eval `{cmd}` — {status}",
        "",
    ]

    machine = summary.get("machine") or {}
    if machine:
        lines.append("## Machine State")
        lines.append("")
        lines.append("| Point | Time | load1 | io_full_avg60 | Cold |")
        lines.append("|---|---|---:|---:|---|")
        for key in ("start", "end"):
            st = machine.get(key) or {}
            lines.append(
                f"| {key} | {_fmt_val(st.get('time'))} | {_fmt_val(st.get('load1'))} | "
                f"{_fmt_val(st.get('io_full_avg60'))} | {_fmt_val(st.get('cold', False))} |"
            )
        lines.append("")

    gates = summary.get("gates") or {}
    checks = gates.get("checks") or {}
    failures = gates.get("failures") or []
    if checks or failures:
        lines.append("## Gate Verdicts")
        lines.append("")
        if checks:
            lines.append("| Check | Result |")
            lines.append("|---|---|")
            for k, v in checks.items():
                lines.append(f"| `{k}` | {'PASS' if v else 'FAIL'} |")
            lines.append("")
        if failures:
            lines.append("Failures:")
            for f in failures:
                lines.append(f"- {f}")
            lines.append("")

    metrics = summary.get("metrics") or {}
    if metrics:
        lines.append("## Metrics")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|---|---|")
        for k, v in metrics.items():
            lines.append(f"| `{k}` | {_fmt_val(v)} |")
        lines.append("")

    manifest = summary.get("manifest") or {}
    if manifest:
        lines.append("## Manifest")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(sanitize_json(manifest), indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")

    return "\n".join(lines)


def write_artifacts(out_dir: Path | str, summary: dict[str, Any]) -> tuple[Path, Path]:
    """Atomically write `summary.json` and `report.md` into `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json(summary)
    summary_path = out / "summary.json"
    report_path = out / "report.md"

    tmp_json = out / "summary.json.tmp"
    tmp_md = out / "report.md.tmp"
    tmp_json.write_text(json.dumps(clean, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp_md.write_text(render_markdown(clean), encoding="utf-8")
    os.replace(tmp_json, summary_path)
    os.replace(tmp_md, report_path)
    return summary_path, report_path
