# SPDX-License-Identifier: Apache-2.0
"""Tests for Step 2 seams: quant decoders, UE8M0 <= 246 validation, and tensor packers."""

import os
from pathlib import Path

import gguf
import numpy as np
import pytest

from amiom_convert import pack, quant, rules
from amiom_convert.sources import Checkpoint
from tests.synthetic import write_tiny_1214_checkpoint

QT = gguf.GGMLQuantizationType


def test_validate_ue8m0_boundary() -> None:
    assert quant.MAX_SAFE_UE8M0 == 246
    quant.validate_ue8m0(np.array([0, 127, 246], dtype=np.uint8), name="ok")
    with pytest.raises(ValueError, match="246"):
        quant.validate_ue8m0(np.array([127, 247], dtype=np.uint8), name="too_high")
    with pytest.raises(ValueError, match="246|0xFF"):
        quant.validate_ue8m0(np.array([0xFF], dtype=np.uint8), name="nan_scale")


def test_fold_fp8_to_bf16_exact_and_canonical_neg_zero() -> None:
    # E4M3: 0x38=+1.0, 0x3C=+1.5, 0x80=-0.0, 0xBE=-1.75; scale=128 (2^1 = 2.0)
    w = np.zeros((32, 32), dtype=np.uint8)
    w[0, 0] = 0x38
    w[0, 1] = 0x3C
    w[0, 2] = 0x80
    w[0, 3] = 0xBE
    s = np.array([[128]], dtype=np.uint8)

    raw = pack.fold_fp8_to_bf16(w, s, name="test")
    u16 = np.frombuffer(raw, dtype="<u2").reshape(32, 32)
    f32 = (u16.astype("<u4") << 16).view("<f4")
    assert f32[0, 0] == 2.0
    assert f32[0, 1] == 3.0
    assert u16[0, 2] == 0x0000  # -0.0 canonicalized to +0.0
    assert f32[0, 3] == -3.5


def test_fold_fp8_to_bf16_ue8m0_boundary_and_rejections() -> None:
    # Max finite E4M3 (0x7E = 448.0 = 1.75 * 2^8) * 2^(246-127) = 1.75 * 2^127
    # BF16 bits: exp=254 (0xFE << 7 = 0x7F00) | mantissa 0.75 (0x60) = 0x7F60
    w_max = np.full((32, 32), 0x7E, dtype=np.uint8)
    s_246 = np.array([[246]], dtype=np.uint8)
    raw = pack.fold_fp8_to_bf16(w_max, s_246, name="max_ok")
    u16 = np.frombuffer(raw, dtype="<u2")
    assert (u16 == 0x7F60).all()

    # UE8M0 == 247 must fail immediately, even when weights are zero
    w_zero = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError, match="246"):
        pack.fold_fp8_to_bf16(w_zero, np.array([[247]], dtype=np.uint8), name="scale_247")

    # UE8M0 == 0xFF (NaN) must fail
    with pytest.raises(ValueError, match="246|0xFF"):
        pack.fold_fp8_to_bf16(w_zero, np.array([[0xFF]], dtype=np.uint8), name="scale_ff")

    # FP8 NaN (0x7F / 0xFF) must fail
    w_nan = np.zeros((32, 32), dtype=np.uint8)
    w_nan[0, 0] = 0x7F
    with pytest.raises(ValueError, match="NaN"):
        pack.fold_fp8_to_bf16(w_nan, np.array([[127]], dtype=np.uint8), name="fp8_nan")

    # Non-exact BF16 mantissa: 0x01 (2^-9) * 2^(1 - 127) = 2^-135 (subnormal F32, lower 16 bits non-zero)
    w_sub = np.zeros((32, 32), dtype=np.uint8)
    w_sub[0, 0] = 0x01
    with pytest.raises(ValueError, match="exact BF16"):
        pack.fold_fp8_to_bf16(w_sub, np.array([[1]], dtype=np.uint8), name="inexact_bf16")


def test_pack_mxfp4_slice_layout_neg_zero_and_ue8m0() -> None:
    # 1 row, K=32 (16 packed input bytes, 1 scale byte)
    # Elements 0..15 = 0..15 (includes 0x8 = -0), elements 16..31 = 15..0 (includes 0x8 = -0)
    elems = np.array([*range(16), *reversed(range(16))], dtype=np.uint8)
    w_in = (elems[0::2] | (elems[1::2] << 4)).reshape(1, 16)
    s_in = np.array([[129]], dtype=np.uint8)  # 2^2 = 4.0

    packed = pack.pack_mxfp4_slice(w_in, s_in, name="exp0")
    assert len(packed) == 17
    b = np.frombuffer(packed, dtype=np.uint8)
    assert b[0] == 129
    # Verify ggml block_mxfp4 interleave: byte 1+j = canon(elems[j]) | (canon(elems[16+j]) << 4)
    for j in range(16):
        lo = 0 if elems[j] == 0x8 else int(elems[j])
        hi = 0 if elems[16 + j] == 0x8 else int(elems[16 + j])
        assert int(b[1 + j]) == (lo | (hi << 4))

    # Numerical round-trip via dequant_mxfp4_blocks vs checkpoint dequant_fp4
    ref = quant.dequant_fp4(w_in, s_in)
    got = quant.dequant_mxfp4_blocks(packed, shape=(1, 32))
    assert np.array_equal(got, ref)

    # Boundary scale 246 passes; 247 fails
    pack.pack_mxfp4_slice(w_in, np.array([[246]], dtype=np.uint8), name="exp_246")
    with pytest.raises(ValueError, match="246"):
        pack.pack_mxfp4_slice(w_in, np.array([[247]], dtype=np.uint8), name="exp_247")


def test_write_mxfp4_exps_supports_layers_and_mtp(tmp_path: Path) -> None:
    ckpt_dir = write_tiny_1214_checkpoint(tmp_path / "ckpt")
    ckpt = Checkpoint(ckpt_dir)

    for prefix, layer in (("layers", 0), ("mtp", 2)):
        out = tmp_path / f"{prefix}_{layer}.bin"
        nbytes = (64 // 32) * 17 * 64 * 2
        spec = rules.TensorSpec(
            name=f"{prefix}.{layer}.ffn_gate_exps.weight",
            kind="mxfp4_exps",
            ggml_type=QT.MXFP4,
            ne=(64, 64, 2),
            nbytes=nbytes,
            layer=layer,
            matrix="w1",
            source_prefix=prefix,
        )
        fd = os.open(out, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            digest = pack.write_mxfp4_exps(ckpt, spec, fd, 0)
        finally:
            os.close(fd)
        assert len(digest) == 16
        assert out.stat().st_size == nbytes


def test_write_engram_embed_interleaves_264_bytes_and_validates(tmp_path: Path) -> None:
    ckpt_dir = write_tiny_1214_checkpoint(tmp_path / "ckpt")
    ckpt = Checkpoint(ckpt_dir)
    w_info = ckpt.tensors["layers.0.engram.embed.weight"]
    n_rows = w_info.shape[0]
    spec = rules.TensorSpec(
        name="blk.0.engram_embed.weight",
        kind="engram_embed",
        ggml_type=QT.I8,
        ne=(264, n_rows),
        nbytes=264 * n_rows,
        sources=("layers.0.engram.embed.weight", "layers.0.engram.embed.scale"),
        layer=0,
    )
    out = tmp_path / "engram.bin"
    fd = os.open(out, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        pack.write_engram_embed(ckpt, spec, fd, 0)
    finally:
        os.close(fd)
    got = np.frombuffer(out.read_bytes(), dtype=np.uint8).reshape(n_rows, 264)
    assert np.array_equal(got[:, :256], ckpt.read("layers.0.engram.embed.weight"))
    assert np.array_equal(got[:, 256:], ckpt.read("layers.0.engram.embed.scale"))

    # Corrupt scale byte to 247 -> write_engram_embed must reject UE8M0 > 246
    bad_scale = ckpt.read("layers.0.engram.embed.scale").copy()
    bad_scale[0, 0] = 247
    bad_scale_dir = write_tiny_1214_checkpoint(
        tmp_path / "ckpt_bad_scale",
        extra_tensors={"layers.0.engram.embed.scale": ("F8_E8M0", bad_scale.shape, bad_scale.tobytes())},
    )
    bad_scale_ckpt = Checkpoint(bad_scale_dir)
    fd = os.open(tmp_path / "engram_bad_scale.bin", os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        with pytest.raises(ValueError, match="246"):
            pack.write_engram_embed(bad_scale_ckpt, spec, fd, 0)
    finally:
        os.close(fd)

    # Corrupt FP8 payload byte to 0x7F (NaN) -> write_engram_embed must reject FP8 NaN
    bad_fp8 = ckpt.read("layers.0.engram.embed.weight").copy()
    bad_fp8[0, 0] = 0x7F
    bad_fp8_dir = write_tiny_1214_checkpoint(
        tmp_path / "ckpt_bad_fp8",
        extra_tensors={"layers.0.engram.embed.weight": ("F8_E4M3", bad_fp8.shape, bad_fp8.tobytes())},
    )
    bad_fp8_ckpt = Checkpoint(bad_fp8_dir)
    fd = os.open(tmp_path / "engram_bad_fp8.bin", os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        with pytest.raises(ValueError, match="NaN"):
            pack.write_engram_embed(bad_fp8_ckpt, spec, fd, 0)
    finally:
        os.close(fd)
