# SPDX-License-Identifier: Apache-2.0
"""Strata/ttiom-quality Teacher TSV writer and 1214 Teacher (~5K + 256K) capture."""

import dataclasses
import json
import math
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from amiom_golden import overlap, prompts, store, upstream
from amiom_golden.runner import ChunkedPrefill, Model
from amiom_golden.weights import CheckpointSource, Tokenizer

TOPK = 64
FIELDS = 8 + TOPK
NO_EOS = -1e30
CHUNK = 128
EOS_ID = 1
TAIL_SCORED_256K = 1024


@dataclasses.dataclass(frozen=True)
class Row:
    pos: int
    target: int
    logp_target: float
    argmax: int
    logp_argmax: float
    logp_eos: float | None
    top64: tuple[tuple[int, float], ...]


def _top_ids(x: torch.Tensor) -> torch.Tensor:
    """First TOPK ids per row sorted descending by logit, ties broken to lowest token ID."""
    k = min(TOPK, x.size(-1))
    cand = torch.topk(x, k, dim=-1).indices.sort(dim=-1).values
    order = cand.gather(-1, torch.sort(x.gather(-1, cand), dim=-1, descending=True, stable=True).indices)
    tied = (x >= x.gather(-1, order[:, -1:])).sum(-1) > k
    if tied.any():
        order[tied] = torch.sort(x[tied], dim=-1, descending=True, stable=True).indices[:, :k]
    return order


def rows_from_logits(
    ids: Sequence[int], logits: torch.Tensor, *, eos: int = EOS_ID, pos_offset: int = 0
) -> list[Row]:
    """Build float64 log-softmax Teacher rows for positions `pos_offset .. pos_offset + len(ids) - 2`."""
    n = len(ids) - 1
    if logits.dim() != 2 or logits.size(0) < n:
        raise ValueError(f"logits {tuple(logits.shape)}: need >= {n} rows for {len(ids)} ids")
    vocab = logits.size(1)
    rows: list[Row] = []
    logits_cpu = logits.detach().cpu()
    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        x = logits_cpu[start:end]
        if not torch.isfinite(x).all():
            raise ValueError(f"non-finite logits at row slice [{start}:{end}]")
        lp = x.double()
        lp = lp - lp.logsumexp(-1, keepdim=True)
        order = _top_ids(x)
        top_lp = lp.gather(-1, order).tolist()
        targets = torch.tensor(ids[start + 1 : end + 1], dtype=torch.int64)
        lt = lp.gather(-1, targets[:, None]).squeeze(-1).tolist()
        le = lp[:, eos].tolist() if 0 <= eos < vocab else [None] * x.size(0)
        for j, (top_ids, top_lps) in enumerate(zip(order.tolist(), top_lp, strict=True)):
            top = tuple(zip(top_ids, top_lps, strict=True))
            rows.append(Row(pos_offset + start + j, int(targets[j]), lt[j], top[0][0], top[0][1], le[j], top))
    return rows


def _line(r: Row, eos: int) -> str:
    le = NO_EOS if r.logp_eos is None else r.logp_eos
    lt = r.logp_target
    lt_ne = lt if r.target == eos else math.log(max(1e-300, math.exp(lt) / max(1e-300, 1.0 - math.exp(le))))
    flag = int(r.argmax == r.target)
    head = f"{r.pos}\t{r.target}\t{lt:.6f}\t{r.argmax}\t{r.logp_argmax:.6f}\t{flag}\t{le:.6f}\t{lt_ne:.6f}"
    return head + "".join(f"\t{i}:{lp:.6f}" for i, lp in r.top64) + "\n"


def write_rows(path: Path | str, segments: Mapping[str, Sequence[Row]], *, eos: int = EOS_ID) -> None:
    """Write TSV rows to `path` and segment ranges to `<path>.seg.json` atomically via `.tmp`."""
    path = Path(path)
    seg_path = Path(f"{path}.seg.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    entries, line = [], 0
    with open(f"{path}.tmp", "w", encoding="utf-8") as out:
        for name, rows in segments.items():
            nll, top1 = 0.0, 0
            for r in rows:
                out.write(_line(r, eos))
                nll -= r.logp_target
                top1 += int(r.argmax == r.target)
            n = len(rows)
            ppl, frac = math.exp(nll / max(1, n)), top1 / max(1, n)
            entries.append(
                f'{{"name": "{name}", "first_line": {line}, "end_line": {line + n}, "n": {n}, '
                f'"ppl": {ppl:.6f}, "top1": {frac:.6f}}}'
            )
            line += n
    Path(f"{seg_path}.tmp").write_text('{"segments": [' + ", ".join(entries) + "]}\n", encoding="utf-8")
    os.replace(f"{path}.tmp", path)
    os.replace(f"{seg_path}.tmp", seg_path)


def build_5k_set_ids(checkpoint_dir: Path | str) -> dict:
    """Build `set.ids.json` for the 5 Strata v1 Teacher segments (1,000 tokens each, no BOS)."""
    root = Path(checkpoint_dir)
    upstream.check(root, files=("tokenizer.json",))
    tok = Tokenizer.from_file(root / "tokenizer.json")
    tok_sha = upstream.PINS["tokenizer.json"]
    segments = []
    for name in prompts.SEGMENTS:
        data, _ = prompts._pinned_data(f"{name}.txt", prompts.STRATA_TEXTS[name])
        ids = tok.encode(data.decode("utf-8"))
        if len(ids) < prompts.SEGMENT_LEN:
            raise ValueError(f"{name}: only {len(ids)} tokens (< {prompts.SEGMENT_LEN})")
        segments.append({"name": name, "ids": ids[: prompts.SEGMENT_LEN]})
    return {"version": "v1", "seg_tokens": prompts.SEGMENT_LEN, "tokenizer": tok_sha, "segments": segments}


def capture_teacher_1214(
    *,
    data_dir: Path,
    checkpoint_dir: Path,
    source_repo: Path,
    device: str = "cuda",
    provenance: dict,
    selfcheck_summary: dict | None = None,
    fp32_matmul: bool = False,
    force: bool = False,
    progress=None,
) -> Path:
    """Capture ~5K 5-segment Teacher and 256K coding Teacher into `<data_dir>/teacher-1214/` atomically."""
    final_dir = data_dir / "teacher-1214"
    if final_dir.exists() and not force:
        raise FileExistsError(f"{final_dir} exists; pass --force to replace it")

    # 1. Load calibration 13-grams upfront (fail fast before GPU work)
    cal_dir = data_dir / "calibration"
    cal_ids_path = cal_dir / "ids.u32"
    cal_json_path = cal_dir / "calibration.json"
    cal_sha = upstream.sha256_file(cal_json_path)
    cal_ids_sha = upstream.sha256_file(cal_ids_path)
    cal_ids = overlap.load_u32(cal_ids_path)
    cal_grams = overlap.Grams([cal_ids], gram=overlap.GRAM)

    # 2. Build 5K segment IDs and verify 0 shared 13-grams
    set_ids_obj = build_5k_set_ids(checkpoint_dir)
    shared_5k = 0
    for seg in set_ids_obj["segments"]:
        hits = cal_grams.positions(seg["ids"])
        shared_5k += len(hits)
    if shared_5k != 0:
        raise ValueError(f"5K Teacher set shares {shared_5k} 13-grams with calibration/ids.u32")

    # 3. Assemble 256K coding sample (T = 262,144) strictly 13-gram disjoint
    tok = Tokenizer.from_file(checkpoint_dir / "tokenizer.json")
    ids_256k, coding_files = prompts.assemble_coding_sample(
        source_repo, tok.encode, target_tokens=prompts.CODING_256K_LEN, cal_grams=cal_grams
    )
    shared_256k = len(cal_grams.positions(ids_256k))
    assert shared_256k == 0

    tmp_dir = final_dir.with_name(final_dir.name + ".tmp")
    if tmp_dir.exists():
        store._make_writable(tmp_dir)
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    source = CheckpointSource(checkpoint_dir, cache_dense_cpu=True)
    try:
        # 4. Run ~5K 5-segment Teacher (1,000 tokens each -> 999 scored rows * 5 = 4,995 rows)
        if progress:
            progress("capturing ~5K 5-segment Teacher (5 x 1,000 tokens)")
        model = Model(
            source, device=device, query_chunk=256, tokenizer=tok, stream_weights=True, fp32_matmul=fp32_matmul
        )
        seg_rows: dict[str, list[Row]] = {}
        for seg in set_ids_obj["segments"]:
            name, ids = seg["name"], seg["ids"]
            if progress:
                progress(f"  5K segment: {name} ({len(ids)} tok)")
            logits = model.prefill(torch.tensor([ids], dtype=torch.int64), logits="all")
            assert logits is not None
            seg_rows[name] = rows_from_logits(ids, logits[0], eos=EOS_ID, pos_offset=0)
            del logits
        del model
        if torch.device(device).type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        write_rows(tmp_dir / "teacher.tsv", seg_rows, eos=EOS_ID)
        (tmp_dir / "set.ids.json").write_text(json.dumps(set_ids_obj) + "\n", encoding="utf-8")

        # 5. Run coding-256k via single-pass layer-major ChunkedPrefill (T = 262,144)
        # Drop dense CPU cache so ChunkedPrefill has maximum host RAM headroom
        source.close()
        source_256k = CheckpointSource(checkpoint_dir, cache_dense_cpu=False)
        try:
            if progress:
                progress(f"capturing coding-256k Teacher (T={len(ids_256k)}, tail={TAIL_SCORED_256K} scored rows)")
            cp = ChunkedPrefill(
                source_256k, device=device, tokenizer=tok, fp32_matmul=fp32_matmul, progress=progress
            )
            tail_window = TAIL_SCORED_256K + 1  # 1,025 tokens -> 1,024 scored positions [T-1025, T-1)
            logits_tail = cp.prefill(ids_256k, logits_rows=tail_window, chunk_size=2048, idx_chunk=64)
            pos_offset = len(ids_256k) - tail_window
            rows_256k = rows_from_logits(
                ids_256k[pos_offset:], logits_tail[0], eos=EOS_ID, pos_offset=pos_offset
            )
            assert len(rows_256k) == TAIL_SCORED_256K
            del logits_tail
        finally:
            source_256k.close()

        write_rows(tmp_dir / "teacher-256k.tsv", {"coding-256k": rows_256k}, eos=EOS_ID)
        coding_ids_obj = {
            "version": "v1",
            "n_tokens": len(ids_256k),
            "tokenizer": upstream.PINS["tokenizer.json"],
            "scored_start_pos": pos_offset,
            "scored_end_pos": len(ids_256k) - 1,
            "n_scored": len(rows_256k),
            "source_files": coding_files,
            "segments": [{"name": "coding-256k", "ids": ids_256k}],
        }
        (tmp_dir / "coding-256k.ids.json").write_text(json.dumps(coding_ids_obj) + "\n", encoding="utf-8")

        manifest = {
            "set": "teacher-1214",
            "calibration_sha256": cal_sha,
            "calibration_ids_sha256": cal_ids_sha,
            "shared_13grams": shared_5k + shared_256k,
            "shared_13grams_5k": shared_5k,
            "shared_13grams_256k": shared_256k,
            "teacher_tsv_rows": sum(len(r) for r in seg_rows.values()),
            "teacher_256k_tsv_rows": len(rows_256k),
            "coding_256k_tokens": len(ids_256k),
            "coding_256k_scored_range": [pos_offset, len(ids_256k) - 1],
            "set_ids_sha256": upstream.sha256_file(tmp_dir / "set.ids.json"),
            "coding_256k_ids_sha256": upstream.sha256_file(tmp_dir / "coding-256k.ids.json"),
            "selfcheck": selfcheck_summary,
            "provenance": provenance,
        }
        (tmp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        # Write self-contained SHA256SUMS inside teacher-1214/
        entries = {}
        for p in sorted(tmp_dir.rglob("*")):
            if p.is_file() and p.name != store.SUMS:
                entries[p.relative_to(tmp_dir).as_posix()] = upstream.sha256_file(p)
        (tmp_dir / store.SUMS).write_text(
            "".join(f"{entries[k]}  {k}\n" for k in sorted(entries)), encoding="utf-8"
        )

        # Atomic publish and lock 0555/0444
        if final_dir.exists():
            store._make_writable(final_dir)
            shutil.rmtree(final_dir)
        os.rename(tmp_dir, final_dir)
        for p in sorted(store._walk(final_dir), reverse=True):
            os.chmod(p, 0o555 if p.is_dir() else 0o444)
        return final_dir
    except BaseException:
        if tmp_dir.exists():
            store._make_writable(tmp_dir)
            shutil.rmtree(tmp_dir)
        raise
    finally:
        source.close()
