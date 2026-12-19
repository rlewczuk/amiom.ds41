# SPDX-License-Identifier: Apache-2.0
"""Unit tests for selfcheck fail-closed behavior and CPU/CUDA device guards."""

import argparse
import json
import os

import numpy as np
import pytest
import torch

from amiom_golden import capture, cli, points, prompts, runner, selfcheck, store, teacher, upstream, weights
from test_runner_and_capture import _make_mini_checkpoint


def test_check_kernels_fails_on_missing_and_empty_dirs(tmp_path):
    # Completely missing kernels/ directory
    res_missing = selfcheck.check_kernels(tmp_path, torch.device("cpu"))
    assert res_missing["pass"] is False
    for group in ("gemm", "sparse_attn", "sinkhorn"):
        assert res_missing["sets"][group]["pass"] is False

    # Existing but empty kernels/{gemm,sparse_attn,sinkhorn} directories
    for group in ("gemm", "sparse_attn", "sinkhorn"):
        (tmp_path / "kernels" / group).mkdir(parents=True)
    res_empty = selfcheck.check_kernels(tmp_path, torch.device("cpu"))
    assert res_empty["pass"] is False
    for group in ("gemm", "sparse_attn", "sinkhorn"):
        assert res_empty["sets"][group]["pass"] is False


def test_chain_compare_small_fails_on_missing_golden_files(tmp_path):
    cfg_dir = tmp_path / "small" / "engram"
    ckpt_dir = cfg_dir / "checkpoint"
    _, tok = _make_mini_checkpoint(ckpt_dir, seed=5)

    # First capture a valid golden dump for r0
    src = weights.CheckpointSource(ckpt_dir)
    try:
        model = runner.Model(src, device="cpu", query_chunk=8, tokenizer=tok, stream_weights=False)
        plan = capture.Plan(points=points.POINT_SETS["all"], n_decode=1)
        w = store.SetWriter("r0", root=cfg_dir, source="golden")
        ids = list(range(12))
        capture.capture_prompt(
            model,
            ids,
            plan,
            writer=w,
            fixed={"fixture": "small/engram/r0", "prompt": "r0", "rounding": "official", "commit": "test"},
        )
        w.finish({"set": "r0"})
    finally:
        src.close()

    manifest = {
        "prompts": {
            "r0": {
                "prompt": {"name": "r0", "n_tokens": len(ids), "n_decode": 1},
                "points": sorted(plan.points),
            }
        }
    }
    (cfg_dir / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")

    # Sanity check: complete golden files pass with compared > 0
    ok_res = selfcheck._chain_compare_small(cfg_dir, "r0", torch.device("cpu"), ckpt_dir / "tokenizer.json")
    assert ok_res["pass"] is True
    assert ok_res["compared"] > 0

    # Delete one decode layer file -> must fail closed
    dec_dir = cfg_dir / "r0" / "decode" / "00"
    os.chmod(dec_dir, 0o755)
    (dec_dir / "L00.safetensors").unlink()
    partial_res = selfcheck._chain_compare_small(cfg_dir, "r0", torch.device("cpu"), ckpt_dir / "tokenizer.json")
    assert partial_res["pass"] is False
    assert partial_res["n_failures"] > 0

    # Remove all prefill and decode files -> must fail closed with compared == 0
    for p in list((cfg_dir / "r0").rglob("*.safetensors")):
        os.chmod(p.parent, 0o755)
        p.unlink()
    empty_res = selfcheck._chain_compare_small(cfg_dir, "r0", torch.device("cpu"), ckpt_dir / "tokenizer.json")
    assert empty_res["pass"] is False
    assert empty_res["compared"] == 0
    assert empty_res["n_failures"] > 0


def _forbid_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any torch.cuda call fail if invoked (simulating a GPU host without a GPU lock)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _boom(*args, **kwargs):
        raise AssertionError(f"unexpected torch.cuda call with args={args} kwargs={kwargs}")

    for attr in (
        "empty_cache",
        "reset_peak_memory_stats",
        "max_memory_allocated",
        "get_device_name",
        "get_device_capability",
    ):
        monkeypatch.setattr(torch.cuda, attr, _boom)


def test_provenance_cpu_skips_cuda_and_cuda_passes_parsed_device(tmp_path, monkeypatch):
    monkeypatch.setattr(upstream, "check", lambda ckpt_dir: {"stub": "0" * 64})
    _forbid_cuda(monkeypatch)

    prov_cpu = cli._provenance(tmp_path, device="cpu", fp32_matmul=False)
    assert prov_cpu["gpu"] is None
    assert prov_cpu["compute_capability"] is None

    seen_devs: list[object] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_name",
        lambda d=None: (seen_devs.append(("name", d)), "FakeR9700")[1],
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda d=None: (seen_devs.append(("cap", d)), (12, 0))[1],
    )
    prov_gpu = cli._provenance(tmp_path, device="cuda:2", fp32_matmul=False)
    assert prov_gpu["gpu"] == "FakeR9700"
    assert prov_gpu["arch"] == "gfx1201"
    assert seen_devs == [("name", torch.device("cuda:2")), ("cap", torch.device("cuda:2"))]


def test_cmd_model_and_selfcheck_and_teacher_cpu_never_touch_cuda(tmp_path, monkeypatch):
    ckpt_dir = tmp_path / "ckpt"
    _, _ = _make_mini_checkpoint(ckpt_dir, seed=3)
    data_dir = tmp_path / "data"
    real_root = data_dir / "refdata" / "model" / "real-1214"
    store.write_file("prompts.json", json.dumps({"s1": {"ids": list(range(8))}}).encode(), root=real_root)

    monkeypatch.setattr(upstream, "check", lambda ckpt_dir, **kw: {"stub": "0" * 64})
    monkeypatch.setattr(prompts, "build_prompt", lambda name, ckpt: {"ids": list(range(8))})
    monkeypatch.setitem(capture.PLANS, "s1", capture.Plan(points=points.POINT_SETS["core"], n_decode=1))
    _forbid_cuda(monkeypatch)

    # 1. cli._cmd_model on cpu
    ns = argparse.Namespace(
        data_dir=str(data_dir),
        checkpoint_dir=str(ckpt_dir),
        prompts="s1",
        device="cpu",
        query_chunk=4,
        fp32_matmul=False,
        selfcheck_json=None,
        force=False,
    )
    assert cli._cmd_model(ns) == 0

    # 2. selfcheck.check_s1_determinism on cpu
    det = selfcheck.check_s1_determinism(ckpt_dir, torch.device("cpu"))
    assert det["pass"] is True

    # 3. teacher.capture_teacher_1214 on cpu
    cal_dir = data_dir / "calibration"
    cal_dir.mkdir(parents=True)
    (cal_dir / "ids.u32").write_bytes(np.arange(1000, 1050, dtype=np.uint32).tobytes())
    (cal_dir / "calibration.json").write_text('{"name":"cal"}\n', encoding="utf-8")
    monkeypatch.setattr(
        teacher,
        "build_5k_set_ids",
        lambda _: {"version": "v1", "seg_tokens": 4, "tokenizer": "0" * 64, "segments": [{"name": "code", "ids": [0, 3, 4, 5]}]},
    )
    monkeypatch.setattr(
        prompts,
        "assemble_coding_sample",
        lambda *a, **kw: ([3, 4, 5, 6, 7, 8], ["a.cpp"]),
    )
    monkeypatch.setattr(teacher, "TAIL_SCORED_256K", 4)
    out_dir = teacher.capture_teacher_1214(
        data_dir=data_dir,
        checkpoint_dir=ckpt_dir,
        source_repo=tmp_path,
        device="cpu",
        provenance={"upstream_sha256": dict(upstream.PINS)},
    )
    assert (out_dir / "teacher.tsv").is_file()
    assert (out_dir / "teacher-256k.tsv").is_file()

