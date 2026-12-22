# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the offline DSpark reference capture (tiny synthetic checkpoint/taps)."""

import json
import math
import stat
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from amiom_golden import cli, dspark, kernels, store, upstream, verify
from amiom_golden.weights import CheckpointSource


def _quant_scale_shape(rows: int, cols: int) -> tuple[int, int]:
    return (math.ceil(rows / 32), math.ceil(cols / 32))


def _write_tiny_dspark_checkpoint(ckpt_dir: Path, dim: int = 32) -> dict:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(123)
    cfg = {
        "vocab_size": 32,
        "dim": dim,
        "n_layers": 1,
        "n_heads": 2,
        "head_dim": 512,
        "q_lora_rank": 32,
        "o_groups": 2,
        "o_lora_rank": 16,
        "moe_inter_dim": 32,
        "route_scale": 1.5,
        "swiglu_limit": 10.0,
        "norm_eps": 1e-20,
        "window_size": 8,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "rope_head_dim": 64,
        "score_func": "sqrtsoftplus",
        "gate_temp": 1.0,
        "norm_topk_prob": True,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 1,
        "dspark_markov_rank": 32,
        "dspark_n_routed_experts": 4,
        "dspark_n_activated_experts": 3,
        "dspark_target_layer_ids": [37, 38, 39],
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    tensors: dict[str, torch.Tensor] = {}

    def bf16(name: str, shape: tuple[int, ...], scale: float = 0.05, ones: bool = False) -> None:
        if ones:
            tensors[name] = torch.ones(shape, dtype=torch.bfloat16)
        else:
            tensors[name] = (torch.randn(shape, generator=rng) * scale).bfloat16()

    def f32(name: str, shape: tuple[int, ...], scale: float = 0.05) -> None:
        tensors[name] = (torch.randn(shape, generator=rng) * scale).float()

    def fp8(stem: str, rows: int, cols: int) -> None:
        vals = (torch.randn((rows, cols), generator=rng) * 0.5).clamp(-4.0, 4.0)
        tensors[stem + ".weight"] = vals.to(torch.float8_e4m3fn)
        sr, sc = _quant_scale_shape(rows, cols)
        exps = torch.randint(123, 127, (sr, sc), generator=rng, dtype=torch.uint8)
        tensors[stem + ".scale"] = exps.view(torch.float8_e8m0fnu)

    def fp4(stem: str, rows: int, cols: int) -> None:
        raw = torch.randint(0, 256, (rows, cols // 2), generator=rng, dtype=torch.uint8)
        tensors[stem + ".weight"] = raw.view(torch.int8)
        exps = torch.randint(123, 127, (rows, cols // 32), generator=rng, dtype=torch.uint8)
        tensors[stem + ".scale"] = exps.view(torch.float8_e8m0fnu)

    vocab = cfg["vocab_size"]
    hd = cfg["head_dim"]
    heads = cfg["n_heads"]
    q_lora = cfg["q_lora_rank"]
    og = cfg["o_groups"]
    ol = cfg["o_lora_rank"]
    inter = cfg["moe_inter_dim"]
    experts = cfg["dspark_n_routed_experts"]
    mr = cfg["dspark_markov_rank"]

    bf16("embed.weight", (vocab, dim), 0.2)
    bf16("head.weight", (vocab, dim), 0.2)
    bf16("mtp.0.main_norm.weight", (dim,), ones=True)
    fp8("mtp.0.main_proj", dim, 3 * dim)
    bf16("mtp.2.confidence_head.proj.weight", (1, dim + mr), 0.1)
    bf16("mtp.2.markov_head.embed.weight", (vocab, mr), 0.1)
    bf16("mtp.2.markov_head.head.weight", (vocab, mr), 0.1)
    bf16("mtp.2.norm.weight", (dim,), ones=True)

    for s in range(3):
        p = f"mtp.{s}."
        bf16(p + "attn_norm.weight", (dim,), ones=True)
        bf16(p + "ffn_norm.weight", (dim,), ones=True)
        bf16(p + "attn.q_norm.weight", (q_lora,), ones=True)
        bf16(p + "attn.kv_norm.weight", (hd,), ones=True)
        f32(p + "attn.attn_sink", (heads,), 0.2)
        bf16(p + "ffn.gate.weight", (experts, dim), 0.1)
        f32(p + "ffn.gate.bias", (experts,), 0.05)
        f32(p + "hc_attn_fn", (24, 4 * dim), 0.02)
        f32(p + "hc_attn_base", (24,), 0.02)
        f32(p + "hc_attn_scale", (3,), 0.1)
        f32(p + "hc_ffn_fn", (24, 4 * dim), 0.02)
        f32(p + "hc_ffn_base", (24,), 0.02)
        f32(p + "hc_ffn_scale", (3,), 0.1)
        fp8(p + "attn.wq_a", q_lora, dim)
        fp8(p + "attn.wq_b", heads * hd, q_lora)
        fp8(p + "attn.wkv", hd, dim)
        fp8(p + "attn.wo_a", og * ol, heads * hd // og)
        fp8(p + "attn.wo_b", dim, og * ol)
        fp8(p + "ffn.shared_experts.w1", inter, dim)
        fp8(p + "ffn.shared_experts.w3", inter, dim)
        fp8(p + "ffn.shared_experts.w2", dim, inter)
        for e in range(experts):
            fp4(p + f"ffn.experts.{e}.w1", inter, dim)
            fp4(p + f"ffn.experts.{e}.w3", inter, dim)
            fp4(p + f"ffn.experts.{e}.w2", dim, inter)

    save_file(tensors, ckpt_dir / "model.safetensors")
    return cfg


def _write_tiny_prompts_and_taps(data_dir: Path, cfg: dict) -> dict[str, list[int]]:
    real_root = data_dir / "refdata" / "model" / "real-1214"
    real_root.mkdir(parents=True, exist_ok=True)
    prompts = {
        "s1": [0, 3, 4],
        "s2": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        "c1": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
    }
    (real_root / "prompts.json").write_text(
        json.dumps({k: {"ids": v} for k, v in prompts.items()}, indent=2) + "\n", encoding="utf-8"
    )
    rng = torch.Generator().manual_seed(456)
    dim = cfg["dim"]
    for name, ids in prompts.items():
        prefill = real_root / name / "prefill"
        prefill.mkdir(parents=True, exist_ok=True)
        for layer in (37, 38, 39):
            tensor = (torch.randn((len(ids), 4, dim), generator=rng) * 0.1).bfloat16()
            save_file({"in": tensor}, prefill / f"L{layer:02d}.safetensors")
    return prompts


def _tiny_fixture(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpt"
    data_dir = tmp_path / "data"
    cfg = _write_tiny_dspark_checkpoint(ckpt_dir)
    prompts = _write_tiny_prompts_and_taps(data_dir, cfg)
    return ckpt_dir, data_dir, cfg, prompts


def test_dspark_layout_helpers_and_ties():
    # Partial context (cold start): slots 0..1 valid, rest -1, then draft slots W..W+4.
    row = dspark.build_draft_topk_row(committed_pos=3, valid_len=3, window_size=8, block_size=5)
    assert row[:8] == [0, 1, 2, -1, -1, -1, -1, -1]
    assert row[8:] == [8, 9, 10, 11, 12]
    full = dspark.build_draft_topk_row(committed_pos=11, valid_len=8, window_size=8, block_size=5)
    assert full[:8] == list(range(8))
    assert full[8:] == [8, 9, 10, 11, 12]
    with pytest.raises(ValueError):
        dspark.build_draft_topk_row(0, 0, 0)

    # Wrapped context rows use ring slots (start_pos + j) % window.
    kv = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 4)
    slots = dspark.build_ring_slot_matrix(kv, start_pos=6, window_size=8)
    assert slots.shape == (8, 4)
    assert torch.equal(slots[6], kv[0])
    assert torch.equal(slots[7], kv[1])
    assert torch.equal(slots[0], kv[2])
    assert torch.count_nonzero(slots[1:6]) == 0

    # Fp8E8m0(32) F32 dequant matches the public BF16 helper on BF16-representable values.
    x = (torch.randn((5, 32), generator=torch.Generator().manual_seed(7)) * 0.3).bfloat16()
    ref = kernels.fp8_e8m0(x, 32)[0].float()
    got = dspark._fp8_dequant_f32(x.float())
    assert torch.equal(got, ref)

    # Lowest-ID tie break on equal top logits.
    logits = torch.tensor([0.5, 1.25, 1.25, 0.0], dtype=torch.float32)
    top1, margin = dspark.greedy_top2(logits)
    assert top1 == 1
    assert margin == pytest.approx(0.0)
    top1, margin = dspark.greedy_top2(torch.tensor([0.0, 2.0, 1.5], dtype=torch.float32))
    assert top1 == 1
    assert margin == pytest.approx(0.5)


def test_dspark_cli_capture_schema_perms_and_repeat(tmp_path, monkeypatch):
    ckpt_dir, data_dir, cfg, prompts = _tiny_fixture(tmp_path)
    monkeypatch.setattr(
        cli,
        "_provenance",
        lambda checkpoint_dir, *, device, fp32_matmul: {
            "upstream_sha256": dict(upstream.PINS),
            "git_commit": "test",
            "device": device,
        },
    )
    rc = cli.main(
        [
            "dspark",
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--prompts",
            "s1,s2",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    root = dspark.dspark_root(data_dir)
    assert (root / "SHA256SUMS").is_file()
    dim = cfg["dim"]
    vocab = cfg["vocab_size"]
    window = cfg["window_size"]
    for name in ("s1", "s2"):
        ids = prompts[name]
        rows = min(window, len(ids))
        sdir = root / name
        assert stat.S_IMODE(sdir.stat().st_mode) == 0o555
        weights_path = sdir / "dspark.safetensors"
        assert stat.S_IMODE(weights_path.stat().st_mode) == 0o444
        assert stat.S_IMODE((sdir / "manifest.json").stat().st_mode) == 0o444
        manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["prompt"]["n_tokens"] == len(ids)
        assert manifest["prompt"]["context_rows"] == rows
        assert manifest["prompt"]["anchor_token"] == ids[-1]
        assert manifest["prompt"]["anchor_pos"] == len(ids)
        assert manifest["prompt"]["noise_token_id"] == 1
        assert manifest["deterministic_repeat"] is (name == "s1")
        assert manifest["provenance"]["git_commit"] == "test"
        expected_shapes = {
            "taps": (torch.bfloat16, (rows, 3 * dim)),
            "main_x": (torch.bfloat16, (rows, dim)),
            "stage.0.out": (torch.float32, (5, 4, dim)),
            "stage.1.out": (torch.float32, (5, 4, dim)),
            "stage.2.out": (torch.float32, (5, 4, dim)),
            "h_pre_norm": (torch.float32, (5, dim)),
            "base_logits": (torch.float32, (5, vocab)),
            "markov_logits": (torch.float32, (5, vocab)),
            "draft_tokens": (torch.int32, (5,)),
            "top2_margins": (torch.float32, (5,)),
            "conf_logits": (torch.float32, (5,)),
        }
        with safe_open(str(weights_path), framework="pt", device="cpu") as f:
            assert set(f.keys()) == set(expected_shapes)
            for key, (dtype, shape) in expected_shapes.items():
                t = f.get_tensor(key)
                assert t.dtype == dtype, (key, t.dtype)
                assert tuple(t.shape) == shape, (key, tuple(t.shape))
                if dtype.is_floating_point:
                    assert torch.isfinite(t.float()).all(), key
            tokens = f.get_tensor("draft_tokens")
            assert ((tokens >= 0) & (tokens < vocab)).all()
        assert (sdir / "dspark.safetensors").is_file()
    assert verify.verify_tree(root) > 0
    assert verify.verify_dspark_tree(root, expected_sets=("s1", "s2")) == 2

    # Second invocation skips existing read-only sets.
    rc2 = cli.main(
        [
            "dspark",
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--prompts",
            "s1",
            "--device",
            "cpu",
        ]
    )
    assert rc2 == 0


def test_dspark_determinism_and_missing_taps_fail_cleanly(tmp_path, monkeypatch):
    ckpt_dir, data_dir, cfg, prompts = _tiny_fixture(tmp_path)
    source = CheckpointSource(ckpt_dir)
    try:
        ids = prompts["s1"]
        first = dspark.capture_prompt(source, data_dir, "s1", ids, device="cpu", deterministic_repeat=True)
        assert first[0]["draft_tokens"].dtype == torch.int32
        # assert_bitwise_equal accepts identical runs and rejects a changed value.
        cloned = {k: v.clone() for k, v in first[0].items()}
        dspark.assert_bitwise_equal(first[0], cloned)
        changed = {k: v.clone() for k, v in first[0].items()}
        changed["conf_logits"][2] = changed["conf_logits"][2] + 1e-3
        with pytest.raises(dspark.DeterminismError):
            dspark.assert_bitwise_equal(first[0], changed)

        # Missing L38 dump fails cleanly and leaves no .tmp set directory.
        (data_dir / "refdata" / "model" / "real-1214" / "s1" / "prefill" / "L38.safetensors").unlink()
        with pytest.raises(FileNotFoundError):
            dspark.capture_set(
                source,
                data_dir,
                "s1",
                ids,
                device="cpu",
                force=True,
                provenance={"git_commit": "test"},
            )
        root = dspark.dspark_root(data_dir)
        assert not (root / "s1.tmp").exists()
        assert not (root / "s1").exists()
    finally:
        source.close()


def test_dspark_cli_rejects_unknown_prompt(tmp_path, monkeypatch):
    ckpt_dir, data_dir, _, _ = _tiny_fixture(tmp_path)
    monkeypatch.setattr(
        cli,
        "_provenance",
        lambda checkpoint_dir, *, device, fp32_matmul: {"upstream_sha256": {}, "git_commit": "test"},
    )
    with pytest.raises(ValueError):
        cli.main(
            [
                "dspark",
                "--data-dir",
                str(data_dir),
                "--checkpoint-dir",
                str(ckpt_dir),
                "--prompts",
                "nope",
                "--device",
                "cpu",
            ]
        )
