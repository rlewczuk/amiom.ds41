# SPDX-License-Identifier: Apache-2.0
"""CLI entry point (`amiom-eval`) for all 9 offline evaluation subcommands."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from amiom_eval import __version__
from amiom_eval.client import EngineOptions, find_binary
from amiom_eval.hygiene import GateTimeout, collect_model_targets, machine_state, prepare
from amiom_eval.report import resolve_out_dir, write_artifacts

SUBCOMMANDS = (
    "quality",
    "llama-parity",
    "ced",
    "dspark",
    "multi-session",
    "cache-restore",
    "server-smoke",
    "speed",
    "batch-speed",
)


def _common_parent() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--model", default=None, help="Path to portable GGUF model or shard")
    p.add_argument("--host-model", default=None, help="Optional upstream quantized GGUF overlay")
    p.add_argument("--engram-file", default=None, help="Optional standalone Engram GGUF file")
    p.add_argument("--drafter", default=None, help="DSpark drafter: embedded, off, or GGUF path")
    p.add_argument("--prefill-keep-tokens", type=int, default=None, help="CED prefill keep-tokens tail")
    p.add_argument("--engine", default=None, help="Path to build/amiom executable")
    p.add_argument("--server", default=None, help="Path to build/amiom-server executable")
    p.add_argument("--config", default=None, help="Engine JSON config file")
    p.add_argument("--set", dest="sets", action="append", default=[], metavar="K=V", help="Engine config override")
    p.add_argument("--out", default=None, help="Output directory for summary.json and report.md")
    p.add_argument("--timeout", type=int, default=3600, help="Device-run and request timeout in seconds")
    p.add_argument("--gpus", default=None, help="GPU count (1..4 or 'all'; default all)")
    p.add_argument("--no-ram-lock", action="store_true", help="Omit --ram from scripts/device-run")
    p.add_argument("--cold", action="store_true", help="Wait for quiet machine and drop GGUF page cache")
    p.add_argument("--gate-timeout", type=float, default=1800.0, help="Quiet-machine wait limit in seconds")
    p.add_argument("--fake-backend", action="store_true", help="Run build/amiom --fake-backend directly (no GPUs)")
    return p


def build_parser() -> argparse.ArgumentParser:
    common = _common_parent()
    parser = argparse.ArgumentParser(
        prog="amiom-eval",
        description="Offline evaluation harness for amiom and amiom-server (DeepSeek-V4.1-Flash on AMD RDNA4).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    # 1. quality
    q = sub.add_parser("quality", parents=[common], help="Score token sets against Teacher TSV and check KL/top-1")
    q.add_argument("--ids", required=True, help="JSON file of segment token IDs (e.g. set.ids.json)")
    q.add_argument("--teacher", required=True, help="Teacher TSV file (with .seg.json beside it)")
    q.add_argument("--last", type=int, default=None, help="Score only the last N positions per segment")
    q.add_argument("--prefix-prefill", action="store_true", help="Use Protocol 6 score.start to prefill prefix first")
    q.add_argument("--max-kl", type=float, default=None, help="Fail if overall KL exceeds this threshold")
    q.add_argument("--min-conf-top1", type=float, default=None, help="Fail if confident top-1 is below this threshold")

    # 2. llama-parity
    lp = sub.add_parser("llama-parity", parents=[common], help="Compare compact/BF16 KV against reference TSV")
    lp.add_argument("--ids", required=True, help="JSON file of reference subset token IDs")
    lp.add_argument("--ref-tsv", required=True, help="Reference llama.cpp TSV file (with .seg.json)")
    lp.add_argument("--bf16-kv-check", action="store_true", help="Also run --set kv.format=bf16_debug parity pass")
    lp.add_argument("--teacher-ids", default=None, help="Optional 1214 Teacher ~5K token IDs JSON")
    lp.add_argument("--teacher-tsv", default=None, help="Optional 1214 Teacher TSV")
    lp.add_argument("--max-kl", type=float, default=None, help="Fail if compact-KV KL exceeds threshold")
    lp.add_argument("--max-bf16-kl", type=float, default=None, help="Fail if BF16-KV KL exceeds threshold")
    lp.add_argument("--min-conf-top1", type=float, default=None, help="Fail if confident top-1 is below threshold")

    # 3. ced
    ced = sub.add_parser("ced", parents=[common], help="Compare exact CED (2560) and opt-in CED (140) vs full control")
    ced.add_argument("--ids", default=None, help="Optional JSON file of prompt token IDs (> 2560 tokens)")
    ced.add_argument("--prompt-len", type=int, default=64, help="Synthetic token length when --ids is omitted")
    ced.add_argument("--exact-keep", type=int, default=2560, help="Exact CED keep-tokens setting (default 2560)")
    ced.add_argument("--opt-in-keep", type=int, default=140, help="Opt-in CED keep-tokens setting (default 140)")
    ced.add_argument("--max-exact-kl", type=float, default=None, help="Fail if exact CED vs full KL exceeds threshold")

    # 4. dspark
    ds = sub.add_parser("dspark", parents=[common], help="Verify DSpark parity, GBNF trim, and C1..C16 gating")
    ds.add_argument("--prompt", default="Explain the benefits of continuous batching.", help="Test prompt text")
    ds.add_argument("--max-tokens", type=int, default=16, help="Tokens per parity generation")
    ds.add_argument("--seed", type=int, default=42, help="Seed for stochastic parity check")
    ds.add_argument("--temperature", type=float, default=0.7, help="Temperature for seeded stochastic check")
    ds.add_argument("--top-p", type=float, default=0.95, help="top_p for seeded stochastic check")
    ds.add_argument("--top-k", type=int, default=40, help="top_k for seeded stochastic check")
    ds.add_argument("--min-p", type=float, default=None, help="Optional engine --set sampling.min_p value")
    ds.add_argument("--concurrencies", default="1,2,4,8,16", help="Comma-separated concurrencies to sweep")
    ds.add_argument("--skip-tool-check", action="store_true", help="Skip GBNF/tool Output Constraint trim check")

    # 5. multi-session
    ms = sub.add_parser("multi-session", parents=[common], help="Continuous batching multi-session soak & telemetry")
    ms.add_argument("--profile", choices=("4x1m", "8x500k", "16x250k"), default=None, help="Named multi-session profile")
    ms.add_argument("--sessions", type=int, default=None, help="Override concurrent session count")
    ms.add_argument("--requests", type=int, default=None, help="Total concurrent requests to submit (defaults to sessions)")
    ms.add_argument("--context-length", type=int, default=None, help="Override engine context_length")
    ms.add_argument("--prompt-len", type=int, default=None, help="Override prompt token length per session")
    ms.add_argument("--decode-tokens", type=int, default=16, help="Decode tokens per session")
    ms.add_argument("--via", choices=("engine", "server"), default="engine", help="Drive build/amiom or amiom-server")
    ms.add_argument("--max-stall-ms", type=float, default=500.0, help="Maximum allowed H2D/KFD stall in ms")

    # 6. cache-restore
    cr = sub.add_parser("cache-restore", parents=[common], help="Prompt Cache host/SSD tier restore & parity check")
    cr.add_argument("--prefix-tokens", type=int, default=100000, help="Shared prefix length in tokens")
    cr.add_argument("--decode-tokens", type=int, default=8, help="Tokens to generate after prefix")
    cr.add_argument("--cache-dir", default=None, help="Directory for SSD Tier prompt cache spill")
    cr.add_argument("--via", choices=("engine", "server"), default="engine", help="Drive build/amiom or amiom-server")
    cr.add_argument("--check-ssd-restart", action="store_true", help="Restart engine to verify SSD Tier restore")
    cr.add_argument("--check-even-odd", action="store_true", help="Verify even and odd Restore Point logit & token parity")
    cr.add_argument("--check-coalescing", action="store_true", help="Verify 4-way leader-follower prefill coalescing")
    cr.add_argument("--check-spill", action="store_true", help="Populate >=2x prefixes to force eviction & SSD spill")
    cr.add_argument(
        "--check-smart-points",
        action="store_true",
        help="Verify smart Restore Point capture (head, pre-answer, learned fork below[] DAG)",
    )

    # 7. server-smoke
    ss = sub.add_parser("server-smoke", parents=[common], help="Exercise build/amiom-server HTTP/TLS/SSE endpoints")
    ss.add_argument("--url", default=None, help="Existing server URL (launches managed amiom-server if omitted)")
    ss.add_argument("--tls", action="store_true", help="Launch managed amiom-server with ephemeral self-signed TLS")
    ss.add_argument("--ca-cert", default=None, help="CA certificate bundle for TLS verification")
    ss.add_argument("--insecure", action="store_true", help="Skip TLS certificate verification")
    ss.add_argument("--api-key", default=None, help="Optional Bearer API key")
    ss.add_argument("--max-tokens", type=int, default=8, help="Max tokens per smoke request")

    # 8. speed
    sp = sub.add_parser("speed", parents=[common], help="Single-session cold/warm prefill + decode throughput sweep")
    sp.add_argument("--prompt-lens", default="1024,8192", help="Comma-separated prompt token lengths")
    sp.add_argument("--decode-tokens", type=int, default=32, help="Decode tokens per repetition")
    sp.add_argument("--warmup", type=int, default=1, help="Warmup repetitions before measurement")
    sp.add_argument("--reps", type=int, default=3, help="Measured repetitions per prompt length")
    sp.add_argument("--max-stall-ms", type=float, default=500.0, help="Maximum allowed stall_ms")

    # 9. batch-speed
    bs = sub.add_parser("batch-speed", parents=[common], help="Concurrent decode & TTFT sweep across concurrencies")
    bs.add_argument("--concurrencies", default="1,2,4,8,16", help="Comma-separated concurrencies")
    bs.add_argument("--prompt-len", type=int, default=1024, help="Prompt token length per concurrent request")
    bs.add_argument("--decode-tokens", type=int, default=32, help="Decode tokens per request")
    bs.add_argument("--max-stall-ms", type=float, default=500.0, help="Maximum allowed stall_ms")

    return parser


def _set_key(kv: str) -> str:
    return kv.partition("=")[0].strip()


def engine_options_from_args(
    args: argparse.Namespace,
    *,
    default_sets: Sequence[str] = (),
    extra_sets: Sequence[str] = (),
) -> EngineOptions:
    """Build `EngineOptions` from parsed CLI arguments plus optional default and forced `--set` overrides.

    `default_sets` apply only when their key is absent from caller `--set` flags.
    `extra_sets` append after caller `--set` flags for forced experiment arms (e.g. `kv.format=bf16_debug`).
    """
    user_sets = list(args.sets or [])
    user_keys = {_set_key(kv) for kv in user_sets}
    sets = [kv for kv in default_sets if _set_key(kv) not in user_keys] + user_sets + list(extra_sets)
    return EngineOptions(
        engine=find_binary("amiom", args.engine),
        model=args.model,
        host_model=args.host_model,
        engram_file=args.engram_file,
        drafter=args.drafter,
        prefill_keep_tokens=args.prefill_keep_tokens,
        config=args.config,
        sets=sets,
        gpus=args.gpus,
        ram_lock=not args.no_ram_lock,
        timeout_s=args.timeout,
        fake_backend=bool(args.fake_backend),
    )


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "command": args.command,
        "version": __version__,
        "model": args.model,
        "host_model": args.host_model,
        "engram_file": args.engram_file,
        "drafter": args.drafter,
        "prefill_keep_tokens": args.prefill_keep_tokens,
        "config": args.config,
        "sets": list(args.sets or []),
        "gpus": args.gpus,
        "ram_lock": not args.no_ram_lock,
        "cold": bool(args.cold),
        "fake_backend": bool(args.fake_backend),
    }


def _dispatch_command(name: str) -> Callable[[argparse.Namespace, Path], dict[str, Any]]:
    if name == "quality":
        from amiom_eval.commands.quality import run_quality

        return run_quality
    if name == "llama-parity":
        from amiom_eval.commands.parity_ced import run_llama_parity

        return run_llama_parity
    if name == "ced":
        from amiom_eval.commands.parity_ced import run_ced

        return run_ced
    if name == "dspark":
        from amiom_eval.commands.dspark import run_dspark

        return run_dspark
    if name == "multi-session":
        from amiom_eval.commands.multi_session import run_multi_session

        return run_multi_session
    if name == "cache-restore":
        from amiom_eval.commands.cache_restore import run_cache_restore

        return run_cache_restore
    if name == "server-smoke":
        from amiom_eval.commands.server_smoke import run_server_smoke

        return run_server_smoke
    if name == "speed":
        from amiom_eval.commands.speed import run_speed

        return run_speed
    if name == "batch-speed":
        from amiom_eval.commands.speed import run_batch_speed

        return run_batch_speed
    raise ValueError(f"Unknown command: {name!r}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_dir = resolve_out_dir(args.out, args.command)

    try:
        if args.cold and not args.fake_backend:
            targets = collect_model_targets(model=args.model, engram_file=args.engram_file, drafter=args.drafter)
            start_state = prepare(targets, limit_s=args.gate_timeout)
        else:
            start_state = machine_state() | {"cold": False}
    except GateTimeout as exc:
        summary = {
            "command": args.command,
            "passed": False,
            "manifest": build_manifest(args),
            "machine": {"start": exc.state, "end": machine_state()},
            "metrics": {},
            "gates": {"passed": False, "checks": {"quiet_gate": False}, "failures": [str(exc)]},
        }
        write_artifacts(out_dir, summary)
        print(f"amiom-eval: {exc}", file=sys.stderr)
        return 1

    handler = _dispatch_command(args.command)
    try:
        result = handler(args, out_dir)
    except Exception as exc:
        end_state = machine_state()
        summary = {
            "command": args.command,
            "passed": False,
            "manifest": build_manifest(args),
            "machine": {"start": start_state, "end": end_state},
            "metrics": {},
            "gates": {"passed": False, "checks": {"execution": False}, "failures": [f"{type(exc).__name__}: {exc}"]},
        }
        write_artifacts(out_dir, summary)
        print(f"amiom-eval: {args.command} failed: {exc}", file=sys.stderr)
        return 1

    end_state = machine_state()
    summary = {
        "command": args.command,
        "passed": bool(result.get("passed", False)),
        "manifest": build_manifest(args),
        "machine": {"start": start_state, "end": end_state},
        "metrics": result.get("metrics", {}),
        "gates": result.get("gates", {"passed": bool(result.get("passed", False)), "checks": {}, "failures": []}),
    }
    if "details" in result:
        summary["details"] = result["details"]
    if "memory_ledger" in result:
        summary["memory_ledger"] = result["memory_ledger"]

    write_artifacts(out_dir, summary)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
