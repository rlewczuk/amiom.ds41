# SPDX-License-Identifier: Apache-2.0
"""Strata-compatible quality rows (teacher.tsv + .seg.json) in pure float64 numpy.

Each tab-separated line holds one scored position:
  pos, target, logp(target), argmax, logp(argmax), argmax==target, logp(eos),
  logp(target without eos), followed by 64 `id:logp` fields (natural log, %.6f).
Beside it, `<path>.seg.json` records each segment's line range and summary stats.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

TOPK = 64
FIELDS = 8 + TOPK
NO_EOS = -1e30  # logp(eos) sentinel when eos is outside the vocabulary
CHUNK = 128  # positions per float64 log-softmax chunk


@dataclasses.dataclass(frozen=True)
class Row:
    pos: int
    target: int
    logp_target: float
    argmax: int
    logp_argmax: float
    logp_eos: float | None  # None when eos is outside the vocabulary
    top64: tuple[tuple[int, float], ...]  # (id, logp) descending by logit, ties to lower id


def _top_ids(x: np.ndarray) -> np.ndarray:
    """First TOPK token ids per row in descending logit order (ties to lower id)."""
    rows_n, vocab = x.shape
    k = min(TOPK, vocab)
    if k == vocab:
        # Full stable sort per row: primary -logit ascending, secondary id ascending
        ids = np.broadcast_to(np.arange(vocab, dtype=np.int64), (rows_n, vocab))
        out = np.empty((rows_n, k), dtype=np.int64)
        for i in range(rows_n):
            out[i] = np.lexsort((ids[i], -x[i]))[:k]
        return out

    # Candidate selection via argpartition on -x, then exact tie-aware ordering.
    cand = np.argpartition(-x, k - 1, axis=-1)[:, :k]
    out = np.empty((rows_n, k), dtype=np.int64)
    for i in range(rows_n):
        c = cand[i]
        vals = x[i, c]
        order = np.lexsort((c, -vals))
        ordered_ids = c[order]
        cutoff = x[i, ordered_ids[-1]]
        # If more than k vocabulary entries are >= cutoff, a tie straddles the boundary.
        ge_ids = np.flatnonzero(x[i] >= cutoff)
        if len(ge_ids) > k:
            ge_order = np.lexsort((ge_ids, -x[i, ge_ids]))
            out[i] = ge_ids[ge_order[:k]]
        else:
            out[i] = ordered_ids
    return out


def _logsumexp(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    return m + np.log(np.sum(np.exp(x - m), axis=-1, keepdims=True))


def rows_from_logits(ids: Sequence[int], logits: np.ndarray, eos: int = 1) -> list[Row]:
    """Build Rows for positions 0..len(ids)-2 from logits [>= len(ids)-1, V] in float64."""
    arr = np.asarray(logits)
    n = len(ids) - 1
    if arr.ndim != 2 or arr.shape[0] < n:
        raise ValueError(f"logits {tuple(arr.shape)}: need [{n}, V] or more rows for {len(ids)} ids")
    vocab = arr.shape[1]
    rows: list[Row] = []
    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        x = arr[start:end]
        lp = x.astype(np.float64, copy=False)
        lp = lp - _logsumexp(lp)
        order = _top_ids(x)
        row_idx = np.arange(end - start)[:, None]
        top_lp = lp[row_idx, order]
        targets = np.asarray(ids[start + 1 : end + 1], dtype=np.int64)
        lt = lp[np.arange(end - start), targets]
        has_eos = 0 <= eos < vocab
        le = lp[:, eos] if has_eos else None
        for j in range(end - start):
            top = tuple((int(tid), float(tlp)) for tid, tlp in zip(order[j], top_lp[j], strict=True))
            rows.append(
                Row(
                    pos=start + j,
                    target=int(targets[j]),
                    logp_target=float(lt[j]),
                    argmax=top[0][0],
                    logp_argmax=top[0][1],
                    logp_eos=float(le[j]) if le is not None else None,
                    top64=top,
                )
            )
    return rows


def _line(r: Row, eos: int) -> str:
    le = NO_EOS if r.logp_eos is None else r.logp_eos
    lt = r.logp_target
    lt_ne = lt if r.target == eos else math.log(max(1e-300, math.exp(lt) / max(1e-300, 1.0 - math.exp(le))))
    flag = int(r.argmax == r.target)
    head = f"{r.pos}\t{r.target}\t{lt:.6f}\t{r.argmax}\t{r.logp_argmax:.6f}\t{flag}\t{le:.6f}\t{lt_ne:.6f}"
    return head + "".join(f"\t{i}:{lp:.6f}" for i, lp in r.top64) + "\n"


def write_rows(path: Path | str, segments: Mapping[str, Sequence[Row]], eos: int = 1) -> None:
    """Atomically write segments to `path` and their line ranges to `<path>.seg.json`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seg_path = Path(f"{path}.seg.json")
    entries: list[str] = []
    line = 0
    tmp_tsv = Path(f"{path}.tmp")
    tmp_seg = Path(f"{seg_path}.tmp")
    with open(tmp_tsv, "w", encoding="utf-8") as out:
        for name, rows in segments.items():
            nll = 0.0
            top1 = 0
            for r in rows:
                out.write(_line(r, eos))
                nll -= r.logp_target
                top1 += int(r.argmax == r.target)
            n = len(rows)
            ppl = math.exp(nll / max(1, n))
            frac = top1 / max(1, n)
            entries.append(
                f'{{"name": {json.dumps(name)}, "first_line": {line}, "end_line": {line + n}, "n": {n}, '
                f'"ppl": {ppl:.6f}, "top1": {frac:.6f}}}'
            )
            line += n
    tmp_seg.write_text('{"segments": [' + ", ".join(entries) + "]}\n", encoding="utf-8")
    os.replace(tmp_tsv, path)
    os.replace(tmp_seg, seg_path)


def read_rows(path: Path | str, keep: Mapping[str, range] | None = None) -> dict[str, dict[int, Row]]:
    """Read `<path>` and `<path>.seg.json` into `{segment: {pos: Row}}`."""
    path = Path(path)
    listed = json.loads(Path(f"{path}.seg.json").read_text(encoding="utf-8"))["segments"]
    out: dict[str, dict[int, Row]] = {s["name"]: {} for s in listed}
    segments = sorted(listed, key=lambda s: s["first_line"])
    k = -1
    seg: dict[int, Row] | None = None
    wanted: range | None = None
    with open(path, encoding="utf-8") as lines:
        for n, line in enumerate(lines):
            while k + 1 < len(segments) and n >= segments[k + 1]["first_line"]:
                k += 1
                seg = out[segments[k]["name"]] = {}
                wanted = None if keep is None else keep.get(segments[k]["name"])
            if k < 0 or seg is None or n >= segments[k]["end_line"]:
                continue
            if wanted is not None:
                head = line.split("\t", 1)[0]
                if not head.isdigit() or int(head) not in wanted:
                    continue
            f = line.rstrip("\n").split("\t")
            if len(f) < FIELDS:
                continue
            top = tuple((int(i), float(lp)) for i, lp in (z.split(":") for z in f[8:FIELDS]))
            le = float(f[6])
            seg[int(f[0])] = Row(
                pos=int(f[0]),
                target=int(f[1]),
                logp_target=float(f[2]),
                argmax=int(f[3]),
                logp_argmax=float(f[4]),
                logp_eos=None if le == NO_EOS else le,
                top64=top,
            )
    return out
