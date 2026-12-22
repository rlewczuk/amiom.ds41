# SPDX-License-Identifier: Apache-2.0
"""CLI entry point for amiom-golden (lazy torch imports so `verify` runs on gpu3 without torch/GPU)."""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from amiom_golden import PACKAGE_DIR, upstream, verify


def _git_commit() -> str:
    env_commit = os.environ.get("AMIOM_GIT_COMMIT")
    if env_commit:
        return env_commit
    repo = PACKAGE_DIR.parent.parent
    if not (repo / ".git").exists():
        return "mirror"
    try:
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _provenance(checkpoint_dir: Path, *, device: str, fp32_matmul: bool) -> dict:
    import torch

    pins = upstream.check(checkpoint_dir)
    uv_lock = PACKAGE_DIR / "uv.lock"
    dev = torch.device(device)
    gpu_name = None
    cap = None
    if dev.type == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(dev)
        cap = list(torch.cuda.get_device_capability(dev))
    return {
        "upstream_sha256": pins,
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "gpu": gpu_name,
        "arch": "gfx1201" if cap == [12, 0] else str(cap),
        "compute_capability": cap,
        "fp32_matmul": fp32_matmul,
        "uv_lock_sha256": upstream.sha256_file(uv_lock) if uv_lock.is_file() else None,
        "git_commit": _git_commit(),
        "command": " ".join(["amiom-golden", *sys.argv[1:]]),
        "utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        summary = verify.verify_all(Path(args.data_dir))
    except verify.VerifyError as exc:
        print(f"amiom-golden verify: FAIL\n{exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    print("amiom-golden verify: PASS")
    return 0


def _cmd_prompts(args: argparse.Namespace) -> int:
    from amiom_golden import prompts, store

    ckpt = Path(args.checkpoint_dir)
    real_root = Path(args.data_dir) / "refdata" / "model" / "real-1214"
    entries = prompts.build_all_prompts(ckpt)
    store.write_file("prompts.json", prompts.dumps_prompts(entries), root=real_root, force=args.force)
    print(f"Wrote {real_root / 'prompts.json'} ({len(entries)} prompts)")
    return 0


def _cmd_selfcheck(args: argparse.Namespace) -> int:
    from amiom_golden import selfcheck

    t0 = time.monotonic()
    report = selfcheck.run_all(
        Path(args.data_dir),
        Path(args.checkpoint_dir),
        device=args.device,
        fp32_matmul=args.fp32_matmul,
    )
    report["wall_seconds"] = round(time.monotonic() - t0, 1)
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


def _cmd_model(args: argparse.Namespace) -> int:
    import torch

    from amiom_golden import capture, prompts, runner, store, weights

    ckpt = Path(args.checkpoint_dir)
    real_root = Path(args.data_dir) / "refdata" / "model" / "real-1214"
    prompts_path = real_root / "prompts.json"
    if not prompts_path.is_file():
        entries = prompts.build_all_prompts(ckpt)
        store.write_file("prompts.json", prompts.dumps_prompts(entries), root=real_root, force=False)
    prompts_raw = store.read_file("prompts.json", root=real_root)
    prompts_sha = upstream.sha256_file(prompts_path)
    prompts_map = json.loads(prompts_raw.decode("utf-8"))

    selfcheck_summary = None
    if args.selfcheck_json:
        selfcheck_summary = json.loads(Path(args.selfcheck_json).read_text(encoding="utf-8"))

    names = [s.strip() for s in args.prompts.split(",") if s.strip()]
    for name in names:
        if name not in capture.PLANS:
            raise ValueError(f"unknown model set {name!r}; known: {', '.join(capture.PLANS)}")

    dev = torch.device(args.device)
    use_cuda = dev.type == "cuda" and torch.cuda.is_available()
    prov = _provenance(ckpt, device=args.device, fp32_matmul=args.fp32_matmul)
    tok = weights.Tokenizer.from_file(ckpt / "tokenizer.json")
    source = weights.CheckpointSource(ckpt, cache_dense_cpu=True)
    try:
        model = runner.Model(
            source,
            device=dev,
            query_chunk=args.query_chunk,
            tokenizer=tok,
            stream_weights=True,
            fp32_matmul=args.fp32_matmul,
        )
        for name in names:
            final_dir = real_root / name
            if final_dir.exists() and not args.force:
                print(f"[model] skipping existing set {name}", flush=True)
                continue
            plan = capture.PLANS[name]
            ids = prompts_map[name]["ids"]
            print(
                f"[model] capturing {name} (T={len(ids)}, n_decode={plan.n_decode}, last_n={plan.last_n})",
                flush=True,
            )
            if use_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.monotonic()
            writer = store.SetWriter(name, root=real_root, source="golden", force=args.force)
            try:
                res = capture.capture_prompt(
                    model,
                    ids,
                    plan,
                    writer=writer,
                    fixed={
                        "fixture": f"model/real-1214/{name}",
                        "prompt": name,
                        "rounding": "official",
                        "commit": prov["git_commit"],
                    },
                )
                wall = round(time.monotonic() - t0, 1)
                peak = torch.cuda.max_memory_allocated(dev) if use_cuda else 0
                manifest = {
                    "set": f"model/real-1214/{name}",
                    "prompt": {
                        "name": name,
                        "n_tokens": len(ids),
                        "n_decode": plan.n_decode,
                        "logits_only": False,
                        "cut": None,
                    },
                    "points": sorted(plan.points),
                    "layers": list(range(model.args.n_layers)),
                    "last_n": plan.last_n,
                    "logits_rows": res.logits_rows,
                    "prompts_sha256": prompts_sha,
                    "wall_seconds": wall,
                    "peak_gpu_bytes": peak,
                    "selfcheck": selfcheck_summary,
                    "provenance": prov,
                }
                writer.finish(manifest)
                print(f"[model] finished {name} in {wall}s (peak VRAM {peak / (1 << 30):.2f} GiB)", flush=True)
            except BaseException:
                writer.abort()
                raise
    finally:
        source.close()
    return 0


def _cmd_teacher(args: argparse.Namespace) -> int:
    from amiom_golden import teacher

    ckpt = Path(args.checkpoint_dir)
    selfcheck_summary = None
    if args.selfcheck_json:
        selfcheck_summary = json.loads(Path(args.selfcheck_json).read_text(encoding="utf-8"))
    prov = _provenance(ckpt, device=args.device, fp32_matmul=args.fp32_matmul)
    t0 = time.monotonic()
    out_dir = teacher.capture_teacher_1214(
        data_dir=Path(args.data_dir),
        checkpoint_dir=ckpt,
        source_repo=Path(args.source_repo),
        device=args.device,
        provenance=prov,
        selfcheck_summary=selfcheck_summary,
        fp32_matmul=args.fp32_matmul,
        force=args.force,
        progress=lambda msg: print(f"[teacher] {msg}", flush=True),
    )
    print(f"[teacher] finished {out_dir} in {time.monotonic() - t0:.1f}s", flush=True)
    return 0


def _cmd_dspark(args: argparse.Namespace) -> int:
    from amiom_golden import dspark, weights

    data_dir = Path(args.data_dir)
    ckpt = Path(args.checkpoint_dir)
    prompts_map, prompts_sha = dspark.read_prompts(data_dir)
    names = [s.strip() for s in args.prompts.split(",") if s.strip()]
    for name in names:
        if name not in prompts_map:
            raise ValueError(f"unknown dspark prompt {name!r}; known: {', '.join(sorted(prompts_map))}")
    selfcheck_summary = None
    if args.selfcheck_json:
        selfcheck_summary = json.loads(Path(args.selfcheck_json).read_text(encoding="utf-8"))
    prov = _provenance(ckpt, device=args.device, fp32_matmul=args.fp32_matmul)
    source = weights.CheckpointSource(ckpt, cache_dense_cpu=False)
    try:
        for name in names:
            final = dspark.dspark_root(data_dir) / name
            if final.exists() and not args.force:
                print(f"[dspark] skipping existing set {name}", flush=True)
                continue
            ids = [int(x) for x in prompts_map[name]["ids"]]
            t0 = time.monotonic()
            out = dspark.capture_set(
                source,
                data_dir,
                name,
                ids,
                device=args.device,
                fp32_matmul=args.fp32_matmul,
                force=args.force,
                provenance=prov,
                prompts_sha256=prompts_sha,
                selfcheck_summary=selfcheck_summary,
            )
            print(f"[dspark] finished {name} -> {out} in {time.monotonic() - t0:.1f}s", flush=True)
    finally:
        source.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="amiom-golden", description="DeepSeek-V4.1-Flash-1214 golden & Teacher tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="Verify staged 1214 golden dumps, Teacher logits, and 13-gram disjointness")
    p_ver.add_argument("data_dir", help="Data directory (e.g. /v/data1/amiom or /nfs/data1/amiom)")
    p_ver.set_defaults(func=_cmd_verify)

    p_pr = sub.add_parser("prompts", help="Generate refdata/model/real-1214/prompts.json (CPU only)")
    p_pr.add_argument("--data-dir", default="/v/data1/amiom")
    p_pr.add_argument("--checkpoint-dir", default=str(upstream.DEFAULT_CHECKPOINT_DIR))
    p_pr.add_argument("--force", action="store_true")
    p_pr.set_defaults(func=_cmd_prompts)

    p_sc = sub.add_parser("selfcheck", help="Run mandatory ROCm runner self-checks against REFDATA-1017 & s1")
    p_sc.add_argument("--data-dir", default="/v/data1/amiom")
    p_sc.add_argument("--checkpoint-dir", default=str(upstream.DEFAULT_CHECKPOINT_DIR))
    p_sc.add_argument("--device", default="cuda")
    p_sc.add_argument("--fp32-matmul", action="store_true")
    p_sc.add_argument("--json", default=None, help="Optional path to write JSON selfcheck report")
    p_sc.set_defaults(func=_cmd_selfcheck)

    p_mod = sub.add_parser("model", help="Capture 40-layer 1214 golden sets (s1,s2,c1,cs1,l1)")
    p_mod.add_argument("--data-dir", default="/v/data1/amiom")
    p_mod.add_argument("--checkpoint-dir", default=str(upstream.DEFAULT_CHECKPOINT_DIR))
    p_mod.add_argument("--prompts", default="s1,s2,c1,cs1,l1")
    p_mod.add_argument("--device", default="cuda")
    p_mod.add_argument("--query-chunk", type=int, default=256)
    p_mod.add_argument("--fp32-matmul", action="store_true")
    p_mod.add_argument("--selfcheck-json", default=None)
    p_mod.add_argument("--force", action="store_true")
    p_mod.set_defaults(func=_cmd_model)

    p_tch = sub.add_parser("teacher", help="Capture 1214 Teacher logits (~5K 5-segment + 256K coding sample)")
    p_tch.add_argument("--data-dir", default="/v/data1/amiom")
    p_tch.add_argument("--checkpoint-dir", default=str(upstream.DEFAULT_CHECKPOINT_DIR))
    p_tch.add_argument("--source-repo", default=".")
    p_tch.add_argument("--device", default="cuda")
    p_tch.add_argument("--fp32-matmul", action="store_true")
    p_tch.add_argument("--selfcheck-json", default=None)
    p_tch.add_argument("--force", action="store_true")
    p_tch.set_defaults(func=_cmd_teacher)

    p_dsp = sub.add_parser("dspark", help="Capture offline 1214 DSpark draft reference sets (s1,s2,c1)")
    p_dsp.add_argument("--data-dir", default="/v/data1/amiom")
    p_dsp.add_argument("--checkpoint-dir", default=str(upstream.DEFAULT_CHECKPOINT_DIR))
    p_dsp.add_argument("--prompts", default="s1,s2,c1")
    p_dsp.add_argument("--device", default="cuda")
    p_dsp.add_argument("--fp32-matmul", action="store_true")
    p_dsp.add_argument("--selfcheck-json", default=None)
    p_dsp.add_argument("--force", action="store_true")
    p_dsp.set_defaults(func=_cmd_dspark)

    ns = parser.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main())
