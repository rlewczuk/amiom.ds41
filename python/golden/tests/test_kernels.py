# SPDX-License-Identifier: Apache-2.0
"""Unit tests for upstream pin checking and ROCm/CPU reference kernels."""

import hashlib
import math
import os

import pytest
import torch

from amiom_golden import kernels, upstream


def _device() -> torch.device:
    if os.environ.get("AMIOM_TEST_GPU") == "1":
        return torch.device("cuda")
    return torch.device("cpu")


# --- upstream.check seam


def test_upstream_check_passes_with_matching_pins(tmp_path):
    custom_pins = {}
    for rel, content in [
        ("inference/model.py", b"model"),
        ("inference/config.json", b"{}"),
    ]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        custom_pins[rel] = hashlib.sha256(content).hexdigest()

    got = upstream.check(tmp_path, pins=custom_pins)
    assert got == custom_pins


def test_upstream_check_rejects_modified_or_missing_file(tmp_path):
    p = tmp_path / "inference/model.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"wrong")
    pins = {"inference/model.py": hashlib.sha256(b"expected").hexdigest()}
    with pytest.raises(upstream.UpstreamMismatch, match="inference/model.py"):
        upstream.check(tmp_path, pins=pins)

    with pytest.raises(upstream.UpstreamMismatch, match="missing"):
        upstream.check(tmp_path, pins={"inference/missing.py": "0" * 64})


def test_upstream_default_pins_contain_all_8_1214_files():
    assert len(upstream.PINS) == 8
    assert upstream.PINS["model.safetensors.index.json"] == (
        "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e"
    )
    assert upstream.PINS["encoding/encoding.py"] == (
        "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f"
    )


# --- rounding seam: fp8_e8m0, fp4_e8m0, fp4_e4m3


def test_fp8_e8m0_exact_values_neg_zero_and_floor():
    dev = _device()
    # Row 0: amax = 448 -> scale = 1.0; tests exact E4M3 values, -0.0 preservation, and tie-to-even (1.25->1.25, 1.0625->1.0)
    row0 = [448.0, -448.0, 0.0, -0.0, 1.0, -1.5, 2.0, 1.0625, 1.1875] + [0.0] * 23
    # Row 1: all below floor 1e-4 -> scale = 2^ceil(log2(1e-4 / 448)) = 2^-22
    row1 = [0.0] * 32
    x = torch.tensor([row0, row1], dtype=torch.bfloat16, device=dev)

    y, scale, code = kernels.fp8_e8m0(x, block=32)
    assert y.dtype == torch.bfloat16 and y.shape == (2, 32)
    assert scale.dtype == torch.float32 and scale.shape == (2, 1)
    assert code.dtype == torch.uint8 and code.shape == (2, 32)

    assert scale[0, 0].item() == 1.0
    assert scale[1, 0].item() == 2.0**-22
    assert code[0, 2].item() == 0x00  # +0.0
    assert code[0, 3].item() == 0x80  # -0.0
    # 1.0625 is midpoint between 1.0 (mantissa 0, even) and 1.125 (mantissa 1, odd) -> rounds to 1.0
    assert y[0, 7].item() == 1.0
    # 1.1875 is midpoint between 1.125 (mantissa 1, odd) and 1.25 (mantissa 2, even) -> rounds to 1.25
    assert y[0, 8].item() == 1.25
    # Exact reconstruction: y == code * scale
    reconstructed = (code.view(torch.float8_e4m3fn).float() * scale).bfloat16()
    assert torch.equal(y.view(torch.int16), reconstructed.view(torch.int16))


def test_fp4_e8m0_ties_sign_of_zero_and_floor():
    dev = _device()
    # amax = 6.0 -> scale = 1.0. Test all E2M1 ties-to-even and -0.0
    vals = [
        6.0, -6.0, 0.0, -0.0,
        0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
        -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0,
    ] + [0.0] * 14
    floor_row = [0.0] * 32
    x = torch.tensor([vals, floor_row], dtype=torch.bfloat16, device=dev)

    y, scale, code = kernels.fp4_e8m0(x, block=32)
    assert scale[0, 0].item() == 1.0
    assert scale[1, 0].item() == 2.0**-126
    assert code[0, 2].item() == 0  # +0
    assert code[0, 3].item() == 8  # -0
    # Tie-to-even expected values: 0.25->0, 0.75->1, 1.25->1, 1.75->2, 2.5->2, 3.5->4, 5.0->4
    expected_pos = [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]
    assert y[0, 4:11].cpu().tolist() == expected_pos
    assert y[0, 11:18].cpu().tolist() == [-v for v in expected_pos]
    # -0.25 rounds to -0 (code 8)
    assert code[0, 11].item() == 8


def test_fp4_e4m3_scale_floor_and_saturation():
    dev = _device()
    # Block 0: amax = 9.0 -> s = E4M3(9/6) = 1.5
    b0 = [9.0, 3.0, -1.5] + [0.0] * 13
    # Block 1: amax = 0.0 -> floor 6 * 2^-9 -> s = 2^-9
    b1 = [0.0] * 16
    # Block 2: amax = 4096.0 -> amax/6 = 682.67 -> saturates to E4M3 max 448.0
    b2 = [4096.0] + [0.0] * 15
    x = torch.tensor([b0, b1, b2], dtype=torch.bfloat16, device=dev)

    y, scale, code = kernels.fp4_e4m3(x, block=16)
    assert scale[0, 0].item() == 1.5
    assert scale[1, 0].item() == 2.0**-9
    assert scale[2, 0].item() == 448.0
    # 3.0 / 1.5 = 2.0 -> exact E2M1 value 2.0 * 1.5 = 3.0
    assert y[0, 1].item() == 3.0
    assert y[0, 2].item() == -1.5


# --- GEMM seam: fp8_gemm and fp4_gemm


def test_fp8_gemm_exact_block_scaled_product():
    dev = _device()
    M, N, K = 2, 32, 64
    # A: row 0 all 1.0 (scale 1.0), row 1 all 2.0 (scale 2.0 in block 0, 0.5 in block 1)
    a_vals = torch.ones((M, K), dtype=torch.bfloat16, device=dev)
    a_vals[1, :32] = 2.0
    a_vals[1, 32:] = -0.5
    a_q, a_s = kernels.act_quant(a_vals, block_size=32, scale_fmt="ue8m0", scale_dtype=torch.float8_e8m0fnu)

    # B: all 1.0 in block 0 (K=0..31) with scale 2.0, all 0.5 in block 1 (K=32..63) with scale 4.0 -> effective B = 2.0 everywhere
    b_codes = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=dev)
    b_codes[:, :32] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device=dev)
    b_codes[:, 32:] = torch.tensor(0.5, dtype=torch.float8_e4m3fn, device=dev)
    b_s_f32 = torch.tensor([[2.0, 4.0]], dtype=torch.float32, device=dev)
    b_s = (b_s_f32.view(torch.int32) >> 23).to(torch.uint8).view(torch.float8_e8m0fnu)

    out = kernels.fp8_gemm(a_q, a_s, b_codes, b_s, block_size=32)
    assert out.dtype == torch.bfloat16 and out.shape == (M, N)
    # Row 0: 64 * (1.0 * 2.0) = 128.0
    # Row 1: 32 * (2.0 * 2.0) + 32 * (-0.5 * 2.0) = 128 - 32 = 96.0
    assert torch.allclose(out[0].float(), torch.full((N,), 128.0, device=dev), atol=0.0)
    assert torch.allclose(out[1].float(), torch.full((N,), 96.0, device=dev), atol=0.0)


def test_fp4_gemm_exact_packed_e2m1_product():
    dev = _device()
    M, N, K = 2, 4, 64
    a_vals = torch.ones((M, K), dtype=torch.bfloat16, device=dev)
    a_vals[1] = -1.0
    a_q, a_s = kernels.act_quant(a_vals, block_size=32, scale_fmt="ue8m0", scale_dtype=torch.float8_e8m0fnu)

    # Low nibble = code 2 (1.0), high nibble = code 4 (2.0) -> byte 0x42
    # Each pair sums to 3.0; 16 pairs per 32-block -> block sum = 48.0
    b_packed = torch.full((N, K // 2), 0x42, dtype=torch.uint8, device=dev).view(torch.float4_e2m1fn_x2)
    # Scale 1.0 in block 0, 2.0 in block 1 -> dot with all-1s = 48*1 + 48*2 = 144.0
    b_s_f32 = torch.tensor([[1.0, 2.0]] * N, dtype=torch.float32, device=dev)
    b_s = (b_s_f32.view(torch.int32) >> 23).to(torch.uint8).view(torch.float8_e8m0fnu)

    out = kernels.fp4_gemm(a_q, a_s, b_packed, b_s, act_block_size=32)
    assert out.dtype == torch.bfloat16 and out.shape == (M, N)
    assert torch.allclose(out[0].float(), torch.full((N,), 144.0, device=dev), atol=0.0)
    assert torch.allclose(out[1].float(), torch.full((N,), -144.0, device=dev), atol=0.0)


# --- sparse_attn seam


def test_sparse_attn_all_minus_one_and_single_valid_with_sink():
    dev = _device()
    h, d = 4, 16
    scale = d**-0.5
    q = torch.ones((1, 2, h, d), dtype=torch.bfloat16, device=dev)
    kv = torch.zeros((1, 8, d), dtype=torch.bfloat16, device=dev)
    kv[0, 3, :] = 2.0  # q . kv[3] = 16 * 2 = 32, scaled by 1/4 = 8.0
    sink = torch.tensor([8.0, 0.0, -8.0, 8.0], dtype=torch.float32, device=dev)
    # Query 0: all -1; Query 1: single valid index 3
    topk = torch.full((1, 2, 70), -1, dtype=torch.int32, device=dev)
    topk[0, 1, 5] = 3

    out = kernels.sparse_attn(q, kv, sink, topk, scale)
    assert out.dtype == torch.bfloat16 and out.shape == (1, 2, h, d)
    # Query 0 must be exact zeros (no NaN)
    assert torch.equal(out[0, 0], torch.zeros((h, d), dtype=torch.bfloat16, device=dev))
    # Query 1, head 0: score=8.0, sink=8.0 -> weight = exp(0) / (exp(0)+exp(0)) = 0.5 -> out = 0.5 * 2.0 = 1.0
    assert torch.allclose(out[0, 1, 0].float(), torch.ones(d, device=dev), atol=1e-2)
    # Query 1, head 1: score=8.0, sink=0.0 -> weight = 1 / (1 + exp(-8))
    expected_h1 = 2.0 / (1.0 + math.exp(-8.0))
    assert torch.allclose(out[0, 1, 1].float(), torch.full((d,), expected_h1, device=dev), atol=2e-2)


def test_sparse_attn_chunk_invariance_and_bounds_check():
    dev = _device()
    gen = torch.Generator().manual_seed(42)
    q = torch.randn((1, 10, 8, 32), generator=gen, dtype=torch.bfloat16).to(dev)
    kv = torch.randn((1, 150, 32), generator=gen, dtype=torch.bfloat16).to(dev)
    sink = torch.randn((8,), generator=gen, dtype=torch.float32).to(dev)
    topk = torch.randint(-1, 150, (1, 10, 96), generator=gen, dtype=torch.int32).to(dev)

    out_full = kernels.sparse_attn(q, kv, sink, topk, 32**-0.5, q_chunk=10)
    out_chunked = kernels.sparse_attn(q, kv, sink, topk, 32**-0.5, q_chunk=3)
    assert torch.equal(out_full.view(torch.int16), out_chunked.view(torch.int16))

    bad_topk = topk.clone()
    bad_topk[0, 0, 0] = 150
    with pytest.raises(IndexError):
        kernels.sparse_attn(q, kv, sink, bad_topk, 32**-0.5)


# --- hc_split_sinkhorn seam


def test_hc_split_sinkhorn_zero_input_and_doubly_stochastic():
    dev = _device()
    mixes = torch.zeros((1, 4, 24), dtype=torch.float32, device=dev)
    scale = torch.ones((3,), dtype=torch.float32, device=dev)
    base = torch.zeros((24,), dtype=torch.float32, device=dev)

    pre, post, comb = kernels.hc_split_sinkhorn(mixes, scale, base, hc_mult=4, sinkhorn_iters=20, eps=1e-6)
    assert pre.shape == (1, 4, 4) and post.shape == (1, 4, 4) and comb.shape == (1, 4, 4, 4)
    assert torch.allclose(pre, torch.full_like(pre, 0.5 + 1e-6), atol=1e-6)
    assert torch.allclose(post, torch.full_like(post, 1.0), atol=1e-6)
    assert torch.allclose(comb, torch.full_like(comb, 0.25), atol=1e-5)

    # Random inputs: comb is doubly stochastic (rows and cols sum to ~1)
    gen = torch.Generator().manual_seed(7)
    rmix = torch.randn((1, 8, 24), generator=gen, dtype=torch.float32).to(dev)
    rbase = torch.randn((24,), generator=gen, dtype=torch.float32).to(dev)
    _, _, rcomb = kernels.hc_split_sinkhorn(rmix, scale, rbase, hc_mult=4, sinkhorn_iters=20, eps=1e-6)
    assert (rcomb > 0).all()
    assert torch.allclose(rcomb.sum(dim=-1), torch.ones((1, 8, 4), device=dev), atol=1e-4)
    assert torch.allclose(rcomb.sum(dim=-2), torch.ones((1, 8, 4), device=dev), atol=1e-4)
