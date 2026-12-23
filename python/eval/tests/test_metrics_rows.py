# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for rows.py and metrics.py (pure-numpy float64 Strata parity)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from amiom_eval.metrics import CONFIDENT_NATS, TargetMismatch, compare, pair, per_position
from amiom_eval.rows import FIELDS, NO_EOS, TOPK, Row, read_rows, rows_from_logits, write_rows


def _make_row(
    pos: int,
    target: int,
    logp_target: float,
    top_pairs: list[tuple[int, float]],
    logp_eos: float | None = -5.0,
) -> Row:
    padded = list(top_pairs)
    next_id = 1000
    while len(padded) < TOPK:
        padded.append((next_id, -20.0 - 0.01 * len(padded)))
        next_id += 1
    return Row(
        pos=pos,
        target=target,
        logp_target=logp_target,
        argmax=padded[0][0],
        logp_argmax=padded[0][1],
        logp_eos=logp_eos,
        top64=tuple(padded[:TOPK]),
    )


def test_rows_from_logits_float64_log_softmax_and_tie_breaking():
    # Vocab = 70 (> TOPK=64), 3 ids -> 2 scored positions.
    # Position 0: exact tie between ids 5 and 2 at logit 3.0 -> lower id (2) must win.
    # Position 1: clear winner id 4 at logit 10.0.
    vocab = 70
    logits = np.full((2, vocab), -10.0, dtype=np.float32)
    logits[0, 5] = 3.0
    logits[0, 2] = 3.0
    logits[0, 1] = -2.0  # eos = 1
    logits[1, 4] = 10.0
    logits[1, 1] = 0.0

    ids = [0, 5, 4]
    rows = rows_from_logits(ids, logits, eos=1)
    assert len(rows) == 2

    # Independent hand computation in float64 for pos 0:
    x0 = logits[0].astype(np.float64)
    lse0 = math.log(sum(math.exp(v - float(x0.max())) for v in x0)) + float(x0.max())
    expected_lp_target0 = float(x0[5]) - lse0
    expected_lp_eos0 = float(x0[1]) - lse0

    assert rows[0].pos == 0
    assert rows[0].target == 5
    assert rows[0].argmax == 2  # tie goes to lower id
    assert rows[0].top64[0][0] == 2
    assert rows[0].top64[1][0] == 5
    assert len(rows[0].top64) == TOPK
    assert abs(rows[0].logp_target - expected_lp_target0) < 1e-12
    assert rows[0].logp_eos is not None
    assert abs(rows[0].logp_eos - expected_lp_eos0) < 1e-12

    # Position 1:
    assert rows[1].pos == 1
    assert rows[1].target == 4
    assert rows[1].argmax == 4


def test_rows_from_logits_eos_out_of_vocab():
    logits = np.array([[1.0, 2.0, 0.5]], dtype=np.float64)
    rows = rows_from_logits([0, 1], logits, eos=99)
    assert len(rows) == 1
    assert rows[0].logp_eos is None
    assert len(rows[0].top64) == 3


def test_rows_from_logits_rejects_short_logits():
    logits = np.zeros((1, 8), dtype=np.float64)
    with pytest.raises(ValueError):
        rows_from_logits([0, 1, 2], logits)


def test_write_and_read_rows_round_trip_and_keep_filter(tmp_path: Path):
    r0 = _make_row(0, target=10, logp_target=-0.5, top_pairs=[(10, -0.5), (11, -2.0)], logp_eos=-4.0)
    r1 = _make_row(1, target=12, logp_target=-1.2, top_pairs=[(11, -0.8), (12, -1.2)], logp_eos=None)
    r2 = _make_row(0, target=20, logp_target=-0.25, top_pairs=[(20, -0.25), (21, -3.0)], logp_eos=-6.0)

    tsv = tmp_path / "teacher.tsv"
    write_rows(tsv, {"seg_a": [r0, r1], "seg_b": [r2]}, eos=1)

    seg_meta = json.loads(Path(f"{tsv}.seg.json").read_text())
    assert [s["name"] for s in seg_meta["segments"]] == ["seg_a", "seg_b"]
    assert seg_meta["segments"][0]["first_line"] == 0
    assert seg_meta["segments"][0]["end_line"] == 2
    assert seg_meta["segments"][1]["first_line"] == 2
    assert seg_meta["segments"][1]["end_line"] == 3

    lines = tsv.read_text().splitlines()
    assert len(lines) == 3
    for line in lines:
        assert len(line.split("\t")) == FIELDS

    # Round-trip all rows
    loaded = read_rows(tsv)
    assert list(loaded.keys()) == ["seg_a", "seg_b"]
    assert set(loaded["seg_a"].keys()) == {0, 1}
    assert loaded["seg_a"][0].target == 10
    assert abs(loaded["seg_a"][0].logp_target - (-0.5)) < 1e-6
    assert loaded["seg_a"][1].logp_eos is None
    assert loaded["seg_a"][0].logp_eos == pytest.approx(-4.0, abs=1e-6)
    assert loaded["seg_b"][0].argmax == 20

    # Keep filter reads only requested range in seg_a
    filtered = read_rows(tsv, keep={"seg_a": range(1, 2)})
    assert set(filtered["seg_a"].keys()) == {1}
    assert set(filtered["seg_b"].keys()) == {0}

    # Verify NO_EOS constant round-trip explicitly
    assert NO_EOS == -1e30


def test_compare_hand_computed_kl_ppl_nll_and_confident_top1():
    # Two positions in seg_a:
    # pos 0: Teacher top2 = (10: -0.1, 11: -2.5), margin = 2.4 > CONFIDENT_NATS (1.0) -> confident.
    #        Run agrees on argmax (10), slightly shifted distribution.
    # pos 1: Teacher top2 = (20: -0.6, 21: -1.1), margin = 0.5 <= CONFIDENT_NATS (1.0) -> not confident.
    #        Run disagrees on argmax (21 vs 20).
    assert CONFIDENT_NATS == 1.0
    t0 = _make_row(0, target=10, logp_target=-0.1, top_pairs=[(10, -0.1), (11, -2.5)])
    t1 = _make_row(1, target=20, logp_target=-0.6, top_pairs=[(20, -0.6), (21, -1.1)])
    r0 = _make_row(0, target=10, logp_target=-0.2, top_pairs=[(10, -0.2), (11, -2.2)])
    r1 = _make_row(1, target=20, logp_target=-0.9, top_pairs=[(21, -0.5), (20, -0.9)])

    res = compare({"seg_a": {0: t0, 1: t1}}, {"seg_a": {0: r0, 1: r1}})

    # Independent hand calculation of KL for pos 0 and pos 1
    def hand_kl(t_row: Row, r_row: Row) -> float:
        r_map = dict(r_row.top64)
        r_min = min(lp for _, lp in r_row.top64)
        pr = [math.exp(lp) for _, lp in t_row.top64]
        pa = [math.exp(r_map.get(tid, r_min)) for tid, _ in t_row.top64]
        sr, sa = sum(pr), sum(pa)
        pr = [v / sr for v in pr]
        pa = [v / sa for v in pa]
        return sum(p * math.log(p / q) for p, q in zip(pr, pa, strict=True) if p > 0)

    kl0 = hand_kl(t0, r0)
    kl1 = hand_kl(t1, r1)
    expected_kl = (kl0 + kl1) / 2.0
    expected_nll_t = (0.1 + 0.6) / 2.0
    expected_nll_r = (0.2 + 0.9) / 2.0

    seg = res["seg_a"]
    assert seg["positions"] == 2
    assert seg["top1"] == pytest.approx(0.5, abs=1e-12)
    assert seg["confident"] == 1
    assert seg["top1_confident"] == pytest.approx(1.0, abs=1e-12)
    assert abs(seg["kl"] - expected_kl) < 1e-12
    assert abs(seg["nll_teacher"] - expected_nll_t) < 1e-12
    assert abs(seg["nll"] - expected_nll_r) < 1e-12
    assert abs(seg["ppl_teacher"] - math.exp(expected_nll_t)) < 1e-12
    assert abs(seg["ppl_ref"] - math.exp(expected_nll_t)) < 1e-12
    assert abs(seg["ppl"] - math.exp(expected_nll_r)) < 1e-12

    all_res = res["all"]
    assert all_res["positions"] == 2
    assert abs(all_res["kl"] - expected_kl) < 1e-12
    assert abs(all_res["kl_p99"] - min(kl0, kl1)) < 1e-12  # int(0.99 * 1) == 0 -> sorted[0]
    assert abs(all_res["nll"] - expected_nll_r) < 1e-12
    assert abs(all_res["nll_teacher"] - expected_nll_t) < 1e-12


def test_compare_identical_run_has_zero_kl_and_perfect_top1():
    t0 = _make_row(0, target=10, logp_target=-0.3, top_pairs=[(10, -0.3), (11, -3.0)])
    res = compare({"s": {0: t0}}, {"s": {0: t0}})
    assert abs(res["all"]["kl"]) < 1e-12
    assert res["all"]["top1"] == 1.0
    assert res["all"]["top1_confident"] == 1.0


def test_compare_raises_target_mismatch():
    t0 = _make_row(0, target=10, logp_target=-0.3, top_pairs=[(10, -0.3), (11, -3.0)])
    r0 = _make_row(0, target=99, logp_target=-0.3, top_pairs=[(10, -0.3), (11, -3.0)])
    with pytest.raises(TargetMismatch):
        compare({"s": {0: t0}}, {"s": {0: r0}})


def test_per_position_and_paired_block_bootstrap():
    teacher = {"s": {i: _make_row(i, target=10, logp_target=-0.2, top_pairs=[(10, -0.2), (11, -2.5)]) for i in range(130)}}
    run_good = {"s": {i: _make_row(i, target=10, logp_target=-0.25, top_pairs=[(10, -0.25), (11, -2.4)]) for i in range(130)}}
    run_worse = {"s": {i: _make_row(i, target=10, logp_target=-0.9, top_pairs=[(11, -0.4), (10, -0.9)]) for i in range(130)}}

    pp = per_position("s", teacher["s"], run_good["s"])
    assert len(pp["pos"]) == 130
    assert pp["agree"].all()
    assert pp["confident"].all()

    ci = pair(teacher, run_good, run_worse, seed=42)
    assert ci["top1"]["delta"] == pytest.approx(1.0, abs=1e-12)
    assert ci["top1"]["lo"] <= ci["top1"]["delta"] <= ci["top1"]["hi"]
    assert ci["kl"]["delta"] < 0.0  # run_good has lower KL than run_worse
    assert ci["kl"]["lo"] <= ci["kl"]["delta"] <= ci["kl"]["hi"]

    # base=None compares against Teacher itself
    ci_teacher = pair(teacher, run_good, None, seed=42)
    assert ci_teacher["top1"]["delta"] == pytest.approx(0.0, abs=1e-12)
    assert ci_teacher["kl"]["delta"] >= 0.0
