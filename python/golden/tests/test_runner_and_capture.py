# SPDX-License-Identifier: Apache-2.0
"""Tests for Model, ChunkedPrefill equivalence, RefDump Capture, and SetWriter invariants."""

import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from amiom_golden import capture, points, runner, store, verify, weights


def _device() -> torch.device:
    if os.environ.get("AMIOM_TEST_GPU") == "1":
        return torch.device("cuda")
    return torch.device("cpu")


def _make_tiny_tokenizer(path: Path, vocab_size: int = 64) -> tuple[weights.Tokenizer, int]:
    vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2}
    for i in range(3, vocab_size):
        vocab[f"w{i}"] = i
    hf = HFTokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    hf.pre_tokenizer = Whitespace()
    hf.save(str(path))
    tok = weights.Tokenizer.from_file(path)
    _, comp_vocab = runner.build_compressed_token_map(tok)
    return tok, comp_vocab


def _make_mini_checkpoint(
    ckpt_dir: Path, seed: int = 0, *, window_size: int = 8
) -> tuple[weights.ModelArgs, weights.Tokenizer]:
    """Write a miniature 4-layer checkpoint exercising window, ratio-2, ratio-1, L2-candidates, and Engram."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok, comp_vocab = _make_tiny_tokenizer(ckpt_dir / "tokenizer.json", vocab_size=64)

    # First build layout args to find exact engram table sizes from primes
    base_args = weights.ModelArgs(
        max_batch_size=1,
        max_seq_len=128,
        dtype="fp8",
        expert_dtype="fp4",
        vocab_size=64,
        dim=64,
        moe_inter_dim=64,
        n_layers=4,
        n_mtp_layers=0,
        n_heads=4,
        n_routed_experts=4,
        n_shared_experts=1,
        n_activated_experts=2,
        score_func="sqrtsoftplus",
        gate_temp=1.0,
        norm_topk_prob=True,
        route_scale=1.5,
        swiglu_limit=10.0,
        q_lora_rank=32,
        head_dim=32,
        rope_head_dim=16,
        norm_eps=1e-20,
        o_groups=2,
        o_lora_rank=32,
        window_size=window_size,
        compress_ratios=(0, 2, 1, 1),
        kv_source_layers=(1, 2),
        index_source_layers=(1, 2, 3),
        compress_rope_theta=40000.0,
        original_seq_len=32,
        rope_theta=10000.0,
        rope_factor=4.0,
        beta_fast=32,
        beta_slow=1,
        index_n_heads=8,
        index_head_dim=32,
        index_topk=4,
        candidate_source_layer=2,
        candidate_topk_blocks=2,
        candidate_block_size=4,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        engram_layer_ids=(1, 3),
        engram_num_embeddings=(1, 1),
        engram_max_ngram_size=3,
        engram_vocab_size=16,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_pad_id=2,
        engram_compressed_vocab_size=comp_vocab,
    )
    engram_layout = runner.EngramLayout.from_args(base_args)
    assert engram_layout is not None
    num_emb = tuple(sum(p for ng in layer_p for p in ng) for layer_p in engram_layout.primes)
    args = weights.ModelArgs(**{**base_args.__dict__, "engram_num_embeddings": num_emb})

    inf_dir = ckpt_dir / "inference"
    inf_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = {k: list(v) if isinstance(v, tuple) else v for k, v in args.__dict__.items()}
    (inf_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2) + "\n")

    layout = weights.checkpoint_layout(args)
    gen = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}

    for name, (dtype_name, shape) in layout.items():
        if dtype_name == "BF16":
            scale = 1.0 if name.endswith("norm.weight") else 0.05
            t = torch.ones(shape) if name.endswith("norm.weight") else torch.randn(shape, generator=gen) * scale
            tensors[name] = t.bfloat16()
        elif dtype_name == "F32":
            if name.endswith("_scale"):
                tensors[name] = torch.full(shape, 0.1, dtype=torch.float32)
            else:
                tensors[name] = (torch.randn(shape, generator=gen) * 0.05).float()
        elif dtype_name == "F8_E4M3":
            # Random small E4M3 codes (valid finite codes 0..0x38 and 0x80..0xB8)
            vals = (torch.randn(shape, generator=gen) * 0.5).clamp(-4.0, 4.0)
            tensors[name] = vals.to(torch.float8_e4m3fn)
        elif dtype_name == "F8_E8M0":
            # Small power-of-two scales 2^-4 .. 2^-1 (exponents 123..126)
            exps = torch.randint(123, 127, shape, generator=gen, dtype=torch.uint8)
            tensors[name] = exps.view(torch.float8_e8m0fnu)
        elif dtype_name == "I8":
            # Random packed FP4 bytes
            raw_u8 = torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)
            tensors[name] = raw_u8.view(torch.int8)
        else:
            raise AssertionError(dtype_name)

    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, ckpt_dir / shard)
    index = {"metadata": {}, "weight_map": {k: shard for k in tensors}}
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    return args, tok


@pytest.mark.parametrize("seqlen,chunk_size,window_size", [(22, 6, 8), (21, 6, 8), (22, 5, 8), (21, 5, 8), (13, 5, 1)])
def test_model_and_chunked_prefill_equivalence(tmp_path, seqlen, chunk_size, window_size):
    dev = _device()
    ckpt_dir = tmp_path / "ckpt"
    _, tok = _make_mini_checkpoint(ckpt_dir, seed=13, window_size=window_size)
    src = weights.CheckpointSource(ckpt_dir)

    gen = torch.Generator().manual_seed(99)
    ids = torch.randint(0, 64, (1, seqlen), generator=gen, dtype=torch.int64)
    logits_rows = 5

    m_full = runner.Model(src, device=dev, query_chunk=5, tokenizer=tok, stream_weights=True)
    logits_full = m_full.prefill(ids, logits=logits_rows).cpu()

    m_chunked = runner.ChunkedPrefill(src, device=dev, tokenizer=tok)
    logits_chunked = m_chunked.prefill(
        ids[0].tolist(), logits_rows=logits_rows, chunk_size=chunk_size, idx_chunk=4
    ).cpu()

    assert logits_chunked.shape == logits_full.shape == (1, logits_rows, 64)
    assert torch.isfinite(logits_chunked).all()
    assert torch.equal(logits_full.argmax(-1), logits_chunked.argmax(-1))
    rel_l2 = (logits_full.double() - logits_chunked.double()).norm() / logits_full.double().norm()
    bound = 1e-4 if dev.type == "cpu" else 5e-3
    assert rel_l2.item() < bound


def test_capture_refdump_layout_and_l1_candidates(tmp_path):
    dev = _device()
    ckpt_dir = tmp_path / "ckpt"
    args, tok = _make_mini_checkpoint(ckpt_dir, seed=7)
    src = weights.CheckpointSource(ckpt_dir)
    model = runner.Model(src, device=dev, query_chunk=8, tokenizer=tok, stream_weights=False)

    out_root = tmp_path / "real-1214"
    ids = list(range(22))

    # Capture s1-like (all points, 2 decode steps)
    plan_all = capture.Plan(points=points.POINT_SETS["all"], n_decode=2)
    writer = store.SetWriter("s1", root=out_root, source="golden")
    result = capture.capture_prompt(
        model,
        ids,
        plan_all,
        writer=writer,
        fixed={"fixture": "model/real-1214/s1", "prompt": "s1", "rounding": "official", "commit": "test"},
    )
    writer.finish({"set": "s1", "prompt": {"name": "s1", "n_tokens": len(ids), "n_decode": 2}})

    assert len(result.decode) == 3  # prefill argmax + 2 decode steps
    s1_dir = out_root / "s1"
    assert (s1_dir / "ids.json").is_file()
    assert (s1_dir / "manifest.json").is_file()
    assert (s1_dir / "prefill" / "top.safetensors").is_file()
    assert (s1_dir / "decode" / "01" / "L03.safetensors").is_file()

    with safe_open(str(s1_dir / "prefill" / "L01.safetensors"), framework="pt") as f:
        meta = f.metadata()
        keys = set(f.keys())
    assert meta["source"] == "golden"
    assert meta["phase"] == "prefill"
    assert meta["layer"] == "1"
    assert meta["first_pos"] == "0"
    assert {"in", "out", "engram.gate", "attn.topk", "router.picks", "cache.window"} <= keys

    # Capture l1-like (core + indexer.candidates, last_n=4, 1 decode step)
    plan_l1 = capture.Plan(points=points.POINT_SETS["core"] | {"indexer.candidates"}, n_decode=1, last_n=4)
    w_l1 = store.SetWriter("l1", root=out_root, source="golden")
    capture.capture_prompt(
        model,
        ids,
        plan_l1,
        writer=w_l1,
        fixed={"fixture": "model/real-1214/l1", "prompt": "l1", "rounding": "official", "commit": "test"},
    )
    w_l1.finish({"set": "l1", "prompt": {"name": "l1", "n_tokens": len(ids), "n_decode": 1}})

    with safe_open(str(out_root / "l1" / "prefill" / "L02.safetensors"), framework="pt") as f:
        cand = f.get_tensor("indexer.candidates")
        meta_l1 = f.metadata()
    assert cand.dtype == torch.bool and tuple(cand.shape) == (4, 22)
    assert meta_l1["first_pos"] == "18"
    assert verify.verify_tree(out_root) > 0


def test_set_writer_atomic_readonly_and_nonfinite_rejection(tmp_path):
    root = tmp_path / "store"
    # Non-finite rejection: NaN rejected everywhere; -inf rejected in normal tensor; -inf allowed in cache.score_state
    w = store.SetWriter("bad", root=root, source="golden")
    with pytest.raises(ValueError, match="non-finite"):
        w.add("prefill/top.safetensors", {"logits": torch.tensor([float("nan")])}, {"layer": "top"})
    with pytest.raises(ValueError, match="non-finite"):
        w.add("prefill/L00.safetensors", {"out": torch.tensor([float("-inf")])}, {"layer": "0"})
    w.add("prefill/L01.safetensors", {"cache.score_state": torch.tensor([float("-inf")])}, {"layer": "1"})
    w.abort()
    assert not (root / "bad").exists()
    assert not (root / "bad.tmp").exists()

    # Successful finish sets 0555 dirs / 0444 files and writes SHA256SUMS
    w2 = store.SetWriter("good", root=root, source="golden")
    w2.add("prefill/top.safetensors", {"logits": torch.zeros((2, 4), dtype=torch.float32)}, {"layer": "top"})
    w2.finish({"set": "good"})

    final = root / "good"
    assert stat.S_IMODE(final.stat().st_mode) == 0o555
    assert stat.S_IMODE((final / "manifest.json").stat().st_mode) == 0o444
    assert (root / "SHA256SUMS").is_file()
    assert verify.verify_tree(root) == 2

    with pytest.raises(FileExistsError):
        store.SetWriter("good", root=root, source="golden", force=False)


def test_engram_rows_bulk_handles_short_pread_and_eof(tmp_path, monkeypatch):
    ckpt_dir = tmp_path / "ckpt"
    _make_mini_checkpoint(ckpt_dir, seed=11)
    src = weights.CheckpointSource(ckpt_dir)
    try:
        unique = np.array([0, 3, 7, 11], dtype=np.int64)
        w_ref, s_ref = src.engram_rows_bulk(1, unique)

        real_pread = os.pread
        monkeypatch.setattr(os, "pread", lambda fd, n, offset: real_pread(fd, min(n, 7), offset))
        w_short, s_short = src.engram_rows_bulk(1, unique)
        assert np.array_equal(w_short, w_ref)
        assert np.array_equal(s_short, s_ref)

        monkeypatch.setattr(os, "pread", lambda fd, n, offset: b"")
        with pytest.raises(EOFError):
            src.engram_rows_bulk(1, unique)
    finally:
        src.close()


def test_route_gate_deterministic_on_ties():
    dev = _device()
    args = weights.ModelArgs(
        dim=4,
        n_routed_experts=512,
        n_activated_experts=6,
        score_func="sqrtsoftplus",
        gate_temp=1.0,
        norm_topk_prob=True,
        route_scale=1.0,
    )
    # Construct a [16, 512] tied boundary matching L36 token 0 (three-way tie at rank 6)
    x = torch.zeros((16, 4), dtype=torch.bfloat16, device=dev)
    gate_w = torch.zeros((512, 4), dtype=torch.bfloat16, device=dev)
    bias = torch.zeros((512,), dtype=torch.float32, device=dev)
    bias[370] = 34.0
    bias[111] = 33.0
    bias[336] = 32.5
    bias[221] = 32.2
    bias[215] = 32.1
    bias[[186, 239, 337]] = 32.0

    expected = [370, 111, 336, 221, 215, 186]
    for _ in range(50):
        _, picks = runner._route_gate(x, gate_w, bias, args)
        assert picks[0].cpu().tolist() == expected
