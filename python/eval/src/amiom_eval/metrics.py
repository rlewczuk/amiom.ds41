# SPDX-License-Identifier: Apache-2.0
"""Strata-compatible float64 quality metrics and paired 95% block-bootstrap CIs.

Computes top-1 agreement, confident top-1 agreement (margin > CONFIDENT_NATS),
KL(Teacher || run) over the Teacher's top-64, kl_p99, NLL, and PPL per segment
and across `all`.
"""

from __future__ import annotations

import math

import numpy as np

from amiom_eval.rows import Row

CONFIDENT_NATS = 1.0  # position is confident when Teacher top64[0].logp - top64[1].logp > 1.0
BLOCK = 64  # consecutive positions per bootstrap block within a segment
RESAMPLES = 4000


class TargetMismatch(ValueError):
    """Raised when Teacher and run disagree on the target token at a shared position."""


def _margin(row: Row) -> float:
    if len(row.top64) < 2:
        return float("inf")
    return row.top64[0][1] - row.top64[1][1]


def _segment(name: str, teacher: dict[int, Row], run: dict[int, Row]) -> tuple[int, int, float, float, np.ndarray]:
    """(n, agree, nll_teacher, nll_run, kls) over shared positions in position order."""
    pos = sorted(set(teacher) & set(run))
    if not pos:
        return 0, 0, 0.0, 0.0, np.zeros(0, dtype=np.float64)
    t = [teacher[q] for q in pos]
    r = [run[q] for q in pos]
    for q, a, b in zip(pos, t, r, strict=True):
        if a.target != b.target:
            raise TargetMismatch(f"{name} pos {q}: target {a.target} != {b.target} (not the same text)")
    t_ids = np.array([[i for i, _ in x.top64] for x in t], dtype=np.int64)
    t_lp = np.array([[lp for _, lp in x.top64] for x in t], dtype=np.float64)
    r_ids = np.array([[i for i, _ in x.top64] for x in r], dtype=np.int64)
    r_lp = np.array([[lp for _, lp in x.top64] for x in r], dtype=np.float64)
    match = t_ids[:, :, None] == r_ids[:, None, :]
    last = match.shape[2] - 1 - np.argmax(match[:, :, ::-1], axis=2)
    mapped = np.where(match.any(axis=2), np.take_along_axis(r_lp, last, axis=1), r_lp.min(axis=1, keepdims=True))
    pr = np.exp(t_lp)
    pa = np.exp(mapped)
    pr = pr / pr.sum(axis=1, keepdims=True)
    pa = pa / pa.sum(axis=1, keepdims=True)
    terms = np.where(pr > 0, pr * np.log(np.where(pr > 0, pr, 1.0) / pa), 0.0)
    kls = terms.sum(axis=1)
    agree = sum(a.argmax == b.argmax for a, b in zip(t, r, strict=True))
    nll_t = -float(np.sum([x.logp_target for x in t], dtype=np.float64))
    nll_r = -float(np.sum([x.logp_target for x in r], dtype=np.float64))
    return len(pos), int(agree), nll_t, nll_r, kls


def per_position(name: str, teacher: dict[int, Row], run: dict[int, Row]) -> dict[str, np.ndarray]:
    """Per-position `pos`, `agree`, `kl`, and `confident` over shared positions."""
    pos = sorted(set(teacher) & set(run))
    kls = _segment(name, teacher, run)[4]
    return {
        "pos": np.array(pos, dtype=np.int64),
        "agree": np.array([teacher[q].argmax == run[q].argmax for q in pos], dtype=np.float64),
        "kl": kls,
        "confident": np.array([_margin(teacher[q]) > CONFIDENT_NATS for q in pos], dtype=bool),
    }


def _confident(teacher: dict[int, Row], run: dict[int, Row]) -> tuple[int, int]:
    n = agree = 0
    for q in set(teacher) & set(run):
        if _margin(teacher[q]) > CONFIDENT_NATS:
            n += 1
            agree += int(teacher[q].argmax == run[q].argmax)
    return n, agree


def _ratio(a: int, n: int) -> float:
    return a / n if n else float("nan")


def compare(teacher: dict[str, dict[int, Row]], run: dict[str, dict[int, Row]]) -> dict[str, dict]:
    """Compare run against Teacher per segment and across `all`.

    Includes both `ppl_teacher` and `ppl_ref` (alias) plus `nll` and `nll_teacher`.
    """
    res: dict[str, dict] = {}
    every: list[np.ndarray] = []
    n_all = agree_all = conf_all = conf_agree_all = 0
    nll_t_all = nll_r_all = kl_all = 0.0
    for name, rows in teacher.items():
        n, agree, nll_t, nll_r, kls = _segment(name, rows, run.get(name, {}))
        conf, conf_agree = _confident(rows, run.get(name, {}))
        if n:
            kl_sum = float(kls.sum())
            mean_nll_t = nll_t / n
            mean_nll_r = nll_r / n
            ppl_t = math.exp(mean_nll_t)
            res[name] = {
                "positions": n,
                "top1": agree / n,
                "kl": kl_sum / n,
                "nll": mean_nll_r,
                "nll_teacher": mean_nll_t,
                "ppl": math.exp(mean_nll_r),
                "ppl_teacher": ppl_t,
                "ppl_ref": ppl_t,
                "confident": conf,
                "top1_confident": _ratio(conf_agree, conf),
            }
            kl_all += kl_sum
        every.append(kls)
        n_all += n
        agree_all += agree
        nll_t_all += nll_t
        nll_r_all += nll_r
        conf_all += conf
        conf_agree_all += conf_agree
    kls_all = np.sort(np.concatenate(every)) if every else np.zeros(0, dtype=np.float64)
    d = max(n_all, 1)
    mean_nll_t_all = nll_t_all / d
    mean_nll_r_all = nll_r_all / d
    ppl_t_all = math.exp(mean_nll_t_all)
    res["all"] = {
        "positions": n_all,
        "top1": agree_all / d,
        "kl": kl_all / d,
        "kl_p99": float(kls_all[int(0.99 * (len(kls_all) - 1))]) if len(kls_all) else float("nan"),
        "nll": mean_nll_r_all,
        "nll_teacher": mean_nll_t_all,
        "ppl": math.exp(mean_nll_r_all),
        "ppl_teacher": ppl_t_all,
        "ppl_ref": ppl_t_all,
        "confident": conf_all,
        "top1_confident": _ratio(conf_agree_all, conf_all),
    }
    return res


def blocks(values: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return `(sums, counts)` over consecutive BLOCK-sized chunks per segment."""
    sums: list[float] = []
    ns: list[int] = []
    for x in values:
        for i in range(0, len(x), BLOCK):
            chunk = x[i : i + BLOCK]
            sums.append(float(chunk.sum()))
            ns.append(len(chunk))
    return np.array(sums, dtype=np.float64), np.array(ns, dtype=np.float64)


def _bootstrap(sums: np.ndarray, ns: np.ndarray, seed: int) -> dict[str, float]:
    if not ns.sum():
        return {"delta": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(RESAMPLES, len(sums)))
    n = ns[idx].sum(axis=1)
    keep = n > 0
    if not np.any(keep):
        return {"delta": float(sums.sum() / ns.sum()), "lo": float("nan"), "hi": float("nan")}
    boot = sums[idx].sum(axis=1)[keep] / n[keep]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"delta": float(sums.sum() / ns.sum()), "lo": float(lo), "hi": float(hi)}


def pair(
    teacher: dict[str, dict[int, Row]],
    run: dict[str, dict[int, Row]],
    base: dict[str, dict[int, Row]] | None,
    *,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Paired 95% block-bootstrap CIs of `run - base` for `top1`, `top1_confident`, and `kl`."""
    agree: list[np.ndarray] = []
    conf: list[np.ndarray] = []
    conf_n: list[np.ndarray] = []
    kl: list[np.ndarray] = []
    for name, trows in teacher.items():
        r = per_position(name, trows, run.get(name, {}))
        if not len(r["pos"]):
            continue
        if base is None:
            b_agree = np.ones_like(r["agree"])
            b_kl = np.zeros_like(r["kl"])
        else:
            brows = base.get(name, {})
            missing = [int(p) for p in r["pos"] if p not in brows]
            if missing:
                raise ValueError(f"{name}: base lacks pos {missing[0]}")
            b = per_position(name, trows, {int(p): brows[int(p)] for p in r["pos"]})
            b_agree, b_kl = b["agree"], b["kl"]
        d = r["agree"] - b_agree
        m = r["confident"].astype(np.float64)
        agree.append(d)
        conf.append(d * m)
        conf_n.append(m)
        kl.append(r["kl"] - b_kl)
    s_agree, n = blocks(agree)
    s_conf, _ = blocks(conf)
    n_conf, _ = blocks(conf_n)
    return {
        "top1": _bootstrap(s_agree, n, seed),
        "top1_confident": _bootstrap(s_conf, n_conf, seed),
        "kl": _bootstrap(blocks(kl)[0], n, seed),
    }
