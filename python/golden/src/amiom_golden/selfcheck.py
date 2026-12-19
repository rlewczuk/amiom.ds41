# SPDX-License-Identifier: Apache-2.0
"""Mandatory pre-capture ROCm runner self-checks against REFDATA-1017 and s1 determinism."""

import json
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

from amiom_golden import capture, kernels, prompts, runner, store, upstream, weights

TIE_TOL = 1e-2
KERNEL_REL_L2_BOUND = 1e-3
CHAIN_REL_L2_BOUND = 5e-3


def _read_golden(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    for name, t in tensors.items():
        dtype = meta.get(f"dtype.{name}")
        if dtype is not None:
            tensors[name] = t.view(getattr(torch, dtype))
    return tensors, meta


def _finite_diff(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
    a_d, b_d = a.detach().cpu().double(), b.detach().cpu().double()
    fa, fb = torch.isfinite(a_d), torch.isfinite(b_d)
    if fa.all() and fb.all():
        return a_d - b_d, b_d, True
    x, y = a_d[~fa], b_d[~fb]
    same = torch.equal(fa, fb) and bool(((x == y) | (x.isnan() & y.isnan())).all())
    both = fa & fb
    return a_d[both] - b_d[both], b_d[both], same


def _rel_l2_and_nonfinite(a: torch.Tensor, b: torch.Tensor) -> tuple[float, bool]:
    d, b_fin, same_nf = _finite_diff(a, b)
    diff, norm = d.norm().item(), b_fin.norm().item()
    rel = (0.0 if diff == 0 else float("inf")) if norm == 0 else diff / norm
    return rel, same_nf


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    a_c, b_c = a.detach().cpu().contiguous(), b.detach().cpu().contiguous()
    if a_c.shape != b_c.shape or a_c.dtype != b_c.dtype:
        return False
    size_map = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    dt = size_map[a_c.element_size()]
    return bool(torch.equal(a_c.view(dt), b_c.view(dt)))


def check_rounding(refdata_dir: Path, device: torch.device) -> dict:
    """Verify 100% bitwise exactness across all 3 rounding variants in REFDATA-1017."""
    cases = {
        "fp8_e8m0_32": (kernels.fp8_e8m0, 32),
        "fp4_e8m0_32": (kernels.fp4_e8m0, 32),
        "fp4_e4m3_16": (kernels.fp4_e4m3, 16),
    }
    report: dict[str, dict] = {}
    ok = True
    for name, (fn, block) in cases.items():
        tensors, _ = _read_golden(refdata_dir / "kernels" / "rounding" / f"{name}.safetensors")
        x = tensors["x"].to(device)
        y, scale, code = fn(x, block=block)
        y_eq = _bitwise_equal(y, tensors["y"])
        s_eq = _bitwise_equal(scale, tensors["scale"])
        c_eq = _bitwise_equal(code, tensors["code"])
        passed = y_eq and s_eq and c_eq
        ok = ok and passed
        report[name] = {
            "pass": passed,
            "y_bitwise_equal": y_eq,
            "scale_bitwise_equal": s_eq,
            "code_bitwise_equal": c_eq,
            "elements": int(x.numel()),
        }
    return {"pass": ok, "cases": report}


def check_kernels(refdata_dir: Path, device: torch.device, *, fp32_matmul: bool = False) -> dict:
    """Verify kernels/{gemm,sparse_attn,sinkhorn} meet rel_l2 <= 1e-3 and zero NaN/Inf."""
    results: dict[str, dict] = {}

    # GEMM
    gemm_dir = refdata_dir / "kernels" / "gemm"
    gemm_cases = {}
    gemm_max_rel = 0.0
    for path in sorted(gemm_dir.glob("*.safetensors")):
        t, meta = _read_golden(path)
        args = json.loads(meta["args"])
        kernel_name = meta["kernel"]
        if kernel_name == "fp8_gemm":
            out = kernels.fp8_gemm(
                t["a"].to(device), t["a_s"].to(device), t["b"].to(device), t["b_s"].to(device),
                block_size=args.get("block_size", 32), fp32=fp32_matmul,
            )
        elif kernel_name == "fp4_gemm":
            out = kernels.fp4_gemm(
                t["a"].to(device), t["a_s"].to(device), t["b"].to(device), t["b_s"].to(device),
                act_block_size=args.get("act_block_size", 32), fp32=fp32_matmul,
            )
        else:
            raise ValueError(f"unexpected gemm kernel {kernel_name}")
        rel, same_nf = _rel_l2_and_nonfinite(out, t["c"])
        finite = bool(torch.isfinite(out).all())
        passed = finite and same_nf and rel <= KERNEL_REL_L2_BOUND
        gemm_max_rel = max(gemm_max_rel, rel)
        gemm_cases[path.stem] = {"pass": passed, "rel_l2": rel, "finite": finite}
    results["gemm"] = {
        "pass": bool(gemm_cases) and all(c["pass"] for c in gemm_cases.values()),
        "max_rel_l2": gemm_max_rel,
        "cases": gemm_cases,
    }

    # Sparse attention
    sa_dir = refdata_dir / "kernels" / "sparse_attn"
    sa_cases = {}
    sa_max_rel = 0.0
    for path in sorted(sa_dir.glob("*.safetensors")):
        t, meta = _read_golden(path)
        args = json.loads(meta["args"])
        out = kernels.sparse_attn(
            t["q"].to(device), t["kv"].to(device), t["attn_sink"].to(device), t["topk_idxs"].to(device),
            float(args["softmax_scale"]),
        )
        rel, same_nf = _rel_l2_and_nonfinite(out, t["o"])
        finite = bool(torch.isfinite(out).all())
        passed = finite and same_nf and rel <= KERNEL_REL_L2_BOUND
        sa_max_rel = max(sa_max_rel, rel)
        sa_cases[path.stem] = {"pass": passed, "rel_l2": rel, "finite": finite}
    results["sparse_attn"] = {
        "pass": bool(sa_cases) and all(c["pass"] for c in sa_cases.values()),
        "max_rel_l2": sa_max_rel,
        "cases": sa_cases,
    }

    # Sinkhorn
    sk_dir = refdata_dir / "kernels" / "sinkhorn"
    sk_cases = {}
    sk_max_rel = 0.0
    for path in sorted(sk_dir.glob("*.safetensors")):
        t, meta = _read_golden(path)
        args = json.loads(meta["args"])
        pre, post, comb = kernels.hc_split_sinkhorn(
            t["mixes"].to(device), t["hc_scale"].to(device), t["hc_base"].to(device),
            hc_mult=args.get("hc_mult", 4),
            sinkhorn_iters=args.get("sinkhorn_iters", 20),
            eps=args.get("eps", 1e-6),
        )
        case_rels = {}
        case_ok = True
        for k, out in (("pre", pre), ("post", post), ("comb", comb)):
            rel, same_nf = _rel_l2_and_nonfinite(out, t[k])
            finite = bool(torch.isfinite(out).all())
            case_rels[k] = rel
            sk_max_rel = max(sk_max_rel, rel)
            case_ok = case_ok and finite and same_nf and rel <= KERNEL_REL_L2_BOUND
        sk_cases[path.stem] = {"pass": case_ok, "rel_l2": case_rels}
    results["sinkhorn"] = {
        "pass": bool(sk_cases) and all(c["pass"] for c in sk_cases.values()),
        "max_rel_l2": sk_max_rel,
        "cases": sk_cases,
    }

    ok = all(r["pass"] for r in results.values())
    return {"pass": ok, "sets": results}


# --- Set comparison modulo ties (matching src/ttiom.ds41/python/src/ttiom/ref/golden.py)


def _membership(idx: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros(idx.size(0), n + 1, dtype=torch.bool)
    out.scatter_(1, torch.where(idx < 0, n, idx).long(), True)
    return out[:, :n]


def _sets_untied_count(gold: torch.Tensor, own: torch.Tensor, scores: torch.Tensor | None, tol: float = 0.0) -> int:
    unequal = (gold != own).any(-1)
    if scores is None:
        return int(unequal.sum().item())
    k = gold.sum(-1)
    kth = scores.sort(dim=-1, descending=True).values.gather(1, (k - 1).clamp(min=0).unsqueeze(1))
    diff = gold ^ own
    dist = (scores.double() - kth.double()).abs()
    scale = torch.where(scores.isfinite(), scores.double().abs(), 0.0).amax(-1, keepdim=True)
    tied = (scores == kth) | (dist <= tol * scale)
    ok = (k == own.sum(-1)) & (diff <= tied).all(-1)
    return int((~ok).sum().item())


def _chain_compare_small(
    cfg_dir: Path, prompt_name: str, device: torch.device, tokenizer_path: Path, *, fp32_matmul: bool = False
) -> dict:
    """Run chain-mode comparison on model/small/<cfg>/<prompt> (prefill + all decode steps)."""
    manifest = json.loads((cfg_dir / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["prompts"][prompt_name]
    pdir = cfg_dir / prompt_name
    ids_obj = json.loads((pdir / "ids.json").read_text(encoding="utf-8"))
    prompt_ids = ids_obj["prompt"]
    decode_ids = ids_obj["decode"]
    n_decode = entry["prompt"]["n_decode"]
    n_tokens = len(prompt_ids)
    golden_points = frozenset(entry["points"])

    ckpt_dir = cfg_dir / "checkpoint"
    src = weights.CheckpointSource(ckpt_dir, cache_dense_cpu=False)
    tok_file = ckpt_dir / "tokenizer.json"
    if not tok_file.is_file():
        tok_file = tokenizer_path
    tok = weights.Tokenizer.from_file(tok_file)
    model = runner.Model(
        src, device=device, query_chunk=256, tokenizer=tok, stream_weights=False, fp32_matmul=fp32_matmul
    )
    args = model.args

    file_cache: dict[Path, tuple[dict[str, torch.Tensor], frozenset[str]]] = {}
    scores_cache: dict[tuple, torch.Tensor] = {}
    bias_cache: dict[int, torch.Tensor] = {}
    max_rel_l2 = 0.0
    worst_point = ""
    compared = 0
    failures: list[dict] = []

    def get_file(ctx: runner.HookContext) -> tuple[dict[str, torch.Tensor], frozenset[str]]:
        if ctx.phase == "prefill":
            sub = pdir / "prefill"
        else:
            step = ctx.start_pos - n_tokens
            sub = pdir / "decode" / f"{step:02d}"
        stem = "top.safetensors" if ctx.layer is None else f"L{ctx.layer:02d}.safetensors"
        path = sub / stem
        if path not in file_cache:
            if path.is_file():
                ts, _ = _read_golden(path)
                file_cache[path] = (ts, frozenset(ts.keys()))
            else:
                failures.append(
                    {
                        "phase": ctx.phase,
                        "start_pos": ctx.start_pos,
                        "layer": ctx.layer,
                        "missing_file": str(path),
                    }
                )
                file_cache[path] = ({}, frozenset())
        return file_cache[path]

    def compare_hook(ctx: runner.HookContext, name: str, value: torch.Tensor) -> None:
        nonlocal max_rel_l2, worst_point, compared
        ts, keys = get_file(ctx)
        if name not in keys:
            return
        gold = ts[name]
        own = value.detach().cpu()[0]
        if own.numel() == 0:
            return
        compared += 1
        if name == "router.picks":
            sc = scores_cache.get((ctx.phase, ctx.start_pos, "router.scores", ctx.layer))
            untied = _sets_untied_count(
                _membership(gold, args.n_routed_experts), _membership(own, args.n_routed_experts), sc, tol=0.0
            )
            if untied > 0:
                failures.append({"phase": ctx.phase, "start_pos": ctx.start_pos, "layer": ctx.layer, "point": name, "untied": untied})
        elif name == "attn.topk":
            if ctx.phase == "prefill":
                width, offset = min(value.size(1), args.window_size), value.size(1)
            else:
                width = offset = args.window_size
            win_bad = int((own[:, :width] != gold[:, :width]).any(-1).sum().item())
            if win_bad > 0:
                failures.append({"phase": ctx.phase, "start_pos": ctx.start_pos, "layer": ctx.layer, "point": name, "window_bad": win_bad})
            if args.compress_ratios[ctx.layer] and own.size(1) > width:
                source_l = max(s for s in args.index_source_layers if s <= ctx.layer)
                sc = scores_cache.get((ctx.phase, ctx.start_pos, "indexer.score", source_l))
                _, src_keys = get_file(runner.HookContext(source_l, ctx.phase, ctx.start_pos))
                tol = 0.0 if "indexer.score" in src_keys else TIE_TOL
                own_c = torch.where(own[:, width:] >= 0, own[:, width:] - offset, -1)
                gold_c = torch.where(gold[:, width:] >= 0, gold[:, width:] - offset, -1)
                n = sc.size(1) if sc is not None else int(max(own_c.max().item(), gold_c.max().item())) + 1
                untied = _sets_untied_count(_membership(gold_c, n), _membership(own_c, n), sc, tol=tol)
                if untied > 0:
                    failures.append({"phase": ctx.phase, "start_pos": ctx.start_pos, "layer": ctx.layer, "point": name, "untied": untied})
        elif name == "indexer.candidates":
            block = args.candidate_block_size
            width = own.size(-1)
            own_b = torch.nn.functional.pad(own, (0, -width % block), value=False).unflatten(-1, (-1, block)).any(-1)
            gold_b = torch.nn.functional.pad(gold, (0, -width % block), value=False).unflatten(-1, (-1, block)).any(-1)
            sc = scores_cache.get((ctx.phase, ctx.start_pos, "indexer.score", ctx.layer))
            if sc is not None:
                bscores = torch.nn.functional.pad(sc, (0, -width % block), value=-torch.inf).unflatten(-1, (-1, block)).amax(-1)
                ratio = args.compress_ratios[ctx.layer]
                pos = torch.arange(n_tokens) if ctx.phase == "prefill" else torch.tensor([ctx.start_pos])
                last = ((pos + 1) // ratio - 1).div(block, rounding_mode="floor")
                bscores = bscores.masked_fill(torch.arange(bscores.size(-1)) == last.unsqueeze(-1), torch.inf)
                untied = _sets_untied_count(gold_b, own_b, bscores, tol=0.0)
            else:
                untied = _sets_untied_count(gold_b, own_b, None)
            if untied > 0:
                failures.append({"phase": ctx.phase, "start_pos": ctx.start_pos, "layer": ctx.layer, "point": name, "untied": untied})
        elif own.is_floating_point():
            rel, same_nf = _rel_l2_and_nonfinite(own, gold)
            if rel > max_rel_l2:
                max_rel_l2 = rel
                worst_point = f"{ctx.phase}:L{ctx.layer}:{name}"
            if not same_nf or not (rel <= CHAIN_REL_L2_BOUND):
                failures.append({"phase": ctx.phase, "start_pos": ctx.start_pos, "layer": ctx.layer, "point": name, "rel_l2": rel, "nonfinite_equal": same_nf})
        else:
            if not torch.equal(own, gold):
                failures.append({"phase": ctx.phase, "start_pos": ctx.start_pos, "layer": ctx.layer, "point": name, "equal": False})

    def force_hook(ctx: runner.HookContext, name: str, value: torch.Tensor) -> torch.Tensor | None:
        ts, keys = get_file(ctx)
        if name not in keys:
            return None
        gold = ts[name]
        if gold.numel() == 0:
            return None
        return gold.unsqueeze(0).to(value.device)

    def tail_hook(ctx: runner.HookContext, name: str, value: torch.Tensor) -> None:
        rows = value.detach().cpu()[0].float()
        if name == "router.scores":
            assert ctx.layer is not None
            if ctx.layer not in bias_cache:
                bias_cache[ctx.layer] = src.tensor(f"layers.{ctx.layer}.ffn.gate.bias").float()
            rows = rows + bias_cache[ctx.layer]
        scores_cache[(ctx.phase, ctx.start_pos, name, ctx.layer)] = rows

    h1 = model.add_hook(compare_hook, golden_points)
    h2 = model.add_hook(force_hook, golden_points)
    h3 = model.add_hook(tail_hook, ("router.scores", "indexer.score"))
    try:
        model.prefill(torch.tensor([prompt_ids], dtype=torch.int64), logits="all")
        for k in range(n_decode):
            model.decode(torch.tensor([[decode_ids[k]]], dtype=torch.int64))
    finally:
        h1.remove()
        h2.remove()
        h3.remove()
        src.close()

    if compared == 0:
        failures.append({"error": "no golden tensors compared"})

    return {
        "pass": len(failures) == 0 and compared > 0,
        "compared": compared,
        "max_rel_l2": max_rel_l2,
        "worst_point": worst_point,
        "n_failures": len(failures),
        "first_failures": failures[:5],
    }


def check_small_models(
    refdata_dir: Path, checkpoint_dir: Path, device: torch.device, *, fp32_matmul: bool = False
) -> dict:
    tok_path = checkpoint_dir / "tokenizer.json"
    runs = {}
    ok = True
    for cfg in ("noengram", "engram"):
        cfg_dir = refdata_dir / "model" / "small" / cfg
        for p in ("r0", "r1"):
            res = _chain_compare_small(cfg_dir, p, device, tok_path, fp32_matmul=fp32_matmul)
            runs[f"{cfg}/{p}"] = res
            ok = ok and res["pass"]
    return {"pass": ok, "runs": runs}


def check_s1_determinism(
    checkpoint_dir: Path, device: torch.device, *, fp32_matmul: bool = False
) -> dict:
    """Capture s1 (16-tok parity prompt, all points, 4 decode steps) twice and verify bitwise equality."""
    s1_ids = prompts.build_prompt("s1", checkpoint_dir)["ids"]
    plan = capture.PLANS["s1"]
    fixed = {"fixture": "selfcheck/s1", "prompt": "s1", "rounding": "official", "commit": "selfcheck"}

    with tempfile.TemporaryDirectory(prefix="amiom-golden-det-") as tmp:
        root = Path(tmp)
        for run_name in ("run1", "run2"):
            src = weights.CheckpointSource(checkpoint_dir, cache_dense_cpu=True)
            try:
                tok = weights.Tokenizer.from_file(checkpoint_dir / "tokenizer.json")
                model = runner.Model(
                    src, device=device, query_chunk=256, tokenizer=tok, stream_weights=True, fp32_matmul=fp32_matmul
                )
                w = store.SetWriter(run_name, root=root, source="golden")
                capture.capture_prompt(model, s1_ids, plan, writer=w, fixed=fixed)
                w.finish({"set": run_name})
            finally:
                src.close()
                if torch.device(device).type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        d1, d2 = root / "run1", root / "run2"
        files1 = sorted(p.relative_to(d1).as_posix() for p in d1.rglob("*.safetensors"))
        files2 = sorted(p.relative_to(d2).as_posix() for p in d2.rglob("*.safetensors"))
        mismatches = []
        if files1 != files2:
            mismatches.append("file lists differ")
        else:
            for rel in files1:
                t1, m1 = _read_golden(d1 / rel)
                t2, m2 = _read_golden(d2 / rel)
                if m1 != m2:
                    mismatches.append(f"{rel}: metadata differs")
                    continue
                if set(t1.keys()) != set(t2.keys()):
                    mismatches.append(f"{rel}: keys differ")
                    continue
                for k in sorted(t1.keys()):
                    if not _bitwise_equal(t1[k], t2[k]):
                        mismatches.append(f"{rel}:{k}: tensor bytes differ")
        ids1 = (d1 / "ids.json").read_text(encoding="utf-8")
        ids2 = (d2 / "ids.json").read_text(encoding="utf-8")
        if ids1 != ids2:
            mismatches.append("ids.json differs")

    return {
        "pass": len(mismatches) == 0,
        "files_checked": len(files1),
        "mismatches": mismatches[:10],
    }


def run_all(
    data_dir: Path | str,
    checkpoint_dir: Path | str = upstream.DEFAULT_CHECKPOINT_DIR,
    *,
    device: str = "cuda",
    fp32_matmul: bool = False,
) -> dict:
    dev = torch.device(device)
    refdata_dir = Path(data_dir) / "refdata"
    ckpt_dir = Path(checkpoint_dir)
    pins = upstream.check(ckpt_dir)

    r_round = check_rounding(refdata_dir, dev)
    r_kern = check_kernels(refdata_dir, dev, fp32_matmul=fp32_matmul)
    r_small = check_small_models(refdata_dir, ckpt_dir, dev, fp32_matmul=fp32_matmul)
    r_det = check_s1_determinism(ckpt_dir, dev, fp32_matmul=fp32_matmul)

    overall = r_round["pass"] and r_kern["pass"] and r_small["pass"] and r_det["pass"]
    return {
        "pass": overall,
        "device": str(dev),
        "fp32_matmul": fp32_matmul,
        "upstream_sha256": pins,
        "rounding": r_round,
        "kernels": r_kern,
        "model_small": r_small,
        "determinism_s1": r_det,
    }
