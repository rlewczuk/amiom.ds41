# SPDX-License-Identifier: Apache-2.0
"""Tests for Step 4 seams: resumable build, verify (structural, UE8M0, numerical, dspark-ref), and CLI."""

from pathlib import Path

import gguf
import pytest

from amiom_convert import build, cli, gguf_io, journal, verify
from tests.synthetic import write_tiny_1214_checkpoint

QT = gguf.GGMLQuantizationType
VT = gguf.GGUFValueType


def _write_standalone_dspark_from_embedded(embedded_gguf: Path, out: Path) -> Path:
    """Create a standalone Unsloth-format DSpark GGUF from an embedded model's mtp.* tensors."""
    reader = gguf.GGUFReader(embedded_gguf)
    ref_tensors = []
    payloads = []
    with open(embedded_gguf, "rb") as f:
        for t in reader.tensors:
            if not t.name.startswith("mtp."):
                continue
            rest = t.name.removeprefix("mtp.")
            sa_name = f"blk.{rest}" if rest[0].isdigit() else rest
            ne = tuple(int(x) for x in t.shape)
            ref_tensors.append((sa_name, t.tensor_type, ne, int(t.n_bytes)))
            f.seek(int(t.data_offset))
            payloads.append(f.read(int(t.n_bytes)))

    kvs = [("general.architecture", VT.STRING, "dflash")]
    offsets = gguf_io.write_portable_header(out, kvs, ref_tensors)
    with open(out, "r+b") as f:
        for off, raw in zip(offsets, payloads, strict=True):
            f.seek(off)
            f.write(raw)
    return out


def test_build_and_verify_embed_and_dspark_ref(tmp_path: Path) -> None:
    ckpt = write_tiny_1214_checkpoint(tmp_path / "ckpt", seed=1)
    out = tmp_path / "model.gguf"
    shards = build.build(ckpt, out, split_max_size=0, jobs=2, engram_mode="embed", include_mtp=True)
    assert shards == [out]
    assert not build.journal_path(out).exists()

    dspark_ref = _write_standalone_dspark_from_embedded(out, tmp_path / "dspark-ref.gguf")
    summary = verify.verify(out, checkpoint_dir=ckpt, dspark_ref=dspark_ref)
    assert summary.shard_count == 1
    assert summary.tensor_count > 100
    assert summary.engram_tables == 2
    assert summary.mtp_tensors == 78


def test_build_and_verify_engram_none_and_standalone_modes(tmp_path: Path) -> None:
    ckpt = write_tiny_1214_checkpoint(tmp_path / "ckpt", seed=2)
    main_out = tmp_path / "main.gguf"
    engram_out = tmp_path / "engram.gguf"

    # Sharded main without embedded engram tables (engram_mode="none")
    main_shards = build.build(
        ckpt, main_out, split_max_size=256 * 1024, jobs=2, engram_mode="none", include_mtp=True
    )
    assert len(main_shards) > 1
    s_main = verify.verify(main_shards[0], checkpoint_dir=ckpt)
    assert s_main.shard_count == len(main_shards)
    assert s_main.engram_tables == 0
    assert s_main.mtp_tensors == 78

    # Standalone monolithic Engram file
    eng_shards = build.build(ckpt, engram_out, jobs=1, engram_mode="standalone")
    assert eng_shards == [engram_out]
    s_eng = verify.verify(engram_out, checkpoint_dir=ckpt)
    assert s_eng.shard_count == 1
    assert s_eng.tensor_count == 6
    assert s_eng.engram_tables == 2
    assert s_eng.mtp_tensors == 0


def test_build_no_mtp_omits_mtp_tensors(tmp_path: Path) -> None:
    ckpt = write_tiny_1214_checkpoint(tmp_path / "ckpt", seed=3)
    out = tmp_path / "no_mtp.gguf"
    build.build(ckpt, out, split_max_size=0, jobs=1, engram_mode="none", include_mtp=False)
    s = verify.verify(out, checkpoint_dir=ckpt)
    assert s.mtp_tensors == 0


def test_build_journaled_resume_after_torn_tail(tmp_path: Path) -> None:
    ckpt = write_tiny_1214_checkpoint(tmp_path / "ckpt", seed=4)
    out = tmp_path / "resume.gguf"
    jpath = build.journal_path(out)

    # First run full build, then simulate an interrupted mid-build state with a torn journal tail
    build.build(ckpt, out, split_max_size=0, jobs=1, engram_mode="none", include_mtp=True)
    full_bytes = out.read_bytes()

    # Rebuild from partial journal: keep header + first 5 tensors, append torn line, zero out rest
    from amiom_convert import plan

    p = plan.make_plan(ckpt, out, split_max_size=0, engram_mode="none", include_mtp=True)
    shard = p.shards[0]
    lines: list[journal.Line] = [journal.Header(shard.path.name)]
    for t in shard.tensors[:5]:
        lines.append(journal.Tensor(shard.path.name, t.index, t.spec.name, b"\x00" * 16))
    journal.rewrite(jpath, p.plan_hash, lines)
    with open(jpath, "ab") as f:
        f.write(b"tensor resume.gguf 5 torn_line_without_new")

    # Zero out tensor 5+ bytes in the file so resume MUST rewrite them
    with open(out, "r+b") as f:
        t5_off = shard.tensors[5].offset
        f.seek(t5_off)
        f.write(b"\x00" * (shard.file_size - t5_off))

    build.build(ckpt, out, split_max_size=0, jobs=2, engram_mode="none", include_mtp=True)
    assert not jpath.exists()
    assert out.read_bytes() == full_bytes
    verify.verify(out, checkpoint_dir=ckpt)


def test_verify_rejects_ue8m0_over_246_in_mxfp4_and_engram(tmp_path: Path) -> None:
    ckpt = write_tiny_1214_checkpoint(tmp_path / "ckpt", seed=5)
    out = tmp_path / "bad_scale.gguf"
    build.build(ckpt, out, split_max_size=0, jobs=1, engram_mode="embed", include_mtp=True)

    # Corrupt first scale byte of an MXFP4 tensor to 247
    r = gguf.GGUFReader(out)
    mxfp4_t = next(t for t in r.tensors if t.tensor_type == QT.MXFP4)
    orig = bytearray(out.read_bytes())
    bad_mxfp4 = tmp_path / "bad_mxfp4.gguf"
    buf1 = bytearray(orig)
    buf1[int(mxfp4_t.data_offset)] = 247
    bad_mxfp4.write_bytes(buf1)
    with pytest.raises(verify.VerifyError, match="246"):
        verify.verify(bad_mxfp4)

    # Corrupt first UE8M0 scale byte (offset + 256) of engram_embed to 247
    eng_t = next(t for t in r.tensors if t.name.endswith(".engram_embed.weight"))
    bad_eng = tmp_path / "bad_eng.gguf"
    buf2 = bytearray(orig)
    buf2[int(eng_t.data_offset) + 256] = 247
    bad_eng.write_bytes(buf2)
    with pytest.raises(verify.VerifyError, match="246"):
        verify.verify(bad_eng)


def test_cli_build_and_verify_exit_codes(tmp_path: Path) -> None:
    ckpt = write_tiny_1214_checkpoint(tmp_path / "ckpt", seed=6)
    out = tmp_path / "cli_model.gguf"
    rc = cli.main(
        [
            "build",
            "--checkpoint-dir",
            str(ckpt),
            "--output",
            str(out),
            "--engram-mode",
            "none",
            "--split-max-size",
            "0",
            "--jobs",
            "1",
        ]
    )
    assert rc == 0
    rc_v = cli.main(["verify", str(out), "--checkpoint-dir", str(ckpt)])
    assert rc_v == 0
    assert cli.main(["verify", str(tmp_path / "missing.gguf")]) == 1


def test_cli_build_no_mtp_and_include_mtp_flags(tmp_path: Path) -> None:
    ckpt = write_tiny_1214_checkpoint(tmp_path / "ckpt", seed=7)
    out_no_mtp = tmp_path / "cli_no_mtp.gguf"
    rc = cli.main(
        [
            "build",
            "--checkpoint-dir",
            str(ckpt),
            "--output",
            str(out_no_mtp),
            "--engram-mode",
            "none",
            "--no-mtp",
            "--split-max-size",
            "0",
            "--jobs",
            "1",
            "--quiet",
        ]
    )
    assert rc == 0
    s_no_mtp = verify.verify(out_no_mtp, checkpoint_dir=ckpt)
    assert s_no_mtp.mtp_tensors == 0

    out_with_mtp = tmp_path / "cli_with_mtp.gguf"
    rc_inc = cli.main(
        [
            "build",
            "--checkpoint-dir",
            str(ckpt),
            "--output",
            str(out_with_mtp),
            "--engram-mode",
            "none",
            "--include-mtp",
            "--split-max-size",
            "0",
            "--jobs",
            "1",
            "--quiet",
        ]
    )
    assert rc_inc == 0
    s_with_mtp = verify.verify(out_with_mtp, checkpoint_dir=ckpt)
    assert s_with_mtp.mtp_tensors == 78

    # Mutually exclusive flags must fail with usage error (exit code 2)
    assert (
        cli.main(
            [
                "build",
                "--checkpoint-dir",
                str(ckpt),
                "--output",
                str(tmp_path / "conflict.gguf"),
                "--include-mtp",
                "--no-mtp",
            ]
        )
        == 2
    )


def test_verify_rejects_unexpected_tensor_and_malformed_metadata(tmp_path: Path) -> None:
    from amiom_convert import plan

    ckpt = write_tiny_1214_checkpoint(tmp_path / "ckpt", seed=8)
    p = plan.make_plan(ckpt, tmp_path / "base.gguf", split_max_size=0, engram_mode="none", include_mtp=False)
    shard = p.shards[0]
    base_tensors = [(t.spec.name, t.spec.ggml_type, t.spec.ne, t.spec.nbytes) for t in shard.tensors]

    # 1. Unexpected extra non-vision tensor in main model must be rejected without --checkpoint-dir
    extra_out = tmp_path / "extra_tensor.gguf"
    gguf_io.write_portable_header(extra_out, shard.kvs, [*base_tensors, ("unexpected.extra.weight", QT.F32, (4,), 16)])
    with pytest.raises(verify.VerifyError, match="unexpected tensor"):
        verify.verify(extra_out, check_values=False)

    # 2. Malformed metadata (o_groups=0, short compress_ratios, bad engram_head_dim) must raise VerifyError
    def _write_with_kv(name: str, key: str, new_kv: tuple) -> Path:
        out_p = tmp_path / name
        kvs = [new_kv if kv[0] == key else kv for kv in shard.kvs]
        gguf_io.write_portable_header(out_p, kvs, base_tensors)
        return out_p

    bad_og = _write_with_kv(
        "bad_og.gguf",
        "deepseek41.attention.output_group_count",
        ("deepseek41.attention.output_group_count", VT.UINT32, 0),
    )
    with pytest.raises(verify.VerifyError, match="output_group_count"):
        verify.verify(bad_og, check_values=False)

    bad_cr = _write_with_kv(
        "bad_cr.gguf",
        "deepseek41.attention.compress_ratios",
        ("deepseek41.attention.compress_ratios", VT.ARRAY, [0], VT.INT32),
    )
    with pytest.raises(verify.VerifyError, match="compress_ratios"):
        verify.verify(bad_cr, check_values=False)

    bad_ehd = _write_with_kv(
        "bad_ehd.gguf",
        "deepseek41.engram_head_dim",
        ("deepseek41.engram_head_dim", VT.UINT32, 0),
    )
    with pytest.raises(verify.VerifyError, match="engram_head_dim"):
        verify.verify(bad_ehd, check_values=False)


def test_verify_catches_checkpoint_and_dspark_ref_mismatches(tmp_path: Path) -> None:
    import struct

    ckpt = write_tiny_1214_checkpoint(tmp_path / "ckpt", seed=9)
    out = tmp_path / "model.gguf"
    build.build(ckpt, out, split_max_size=0, jobs=1, engram_mode="none", include_mtp=True)

    # 1. Flip a valid finite F32 value in output_norm.weight -> value scan passes, --checkpoint-dir fails
    r = gguf.GGUFReader(out)
    norm_t = next(t for t in r.tensors if t.name == "output_norm.weight")
    bad_ckpt_gguf = tmp_path / "bad_ckpt.gguf"
    raw = bytearray(out.read_bytes())
    off = int(norm_t.data_offset)
    orig_val = struct.unpack_from("<f", raw, off)[0]
    struct.pack_into("<f", raw, off, orig_val + 1.0)
    bad_ckpt_gguf.write_bytes(raw)
    verify.verify(bad_ckpt_gguf)  # structural + value scan still passes
    with pytest.raises(verify.VerifyError, match="output_norm.weight"):
        verify.verify(bad_ckpt_gguf, checkpoint_dir=ckpt)

    # 2. Value mismatch in standalone --dspark-ref -> verify fails
    dspark_ref = _write_standalone_dspark_from_embedded(out, tmp_path / "dspark-ref.gguf")
    dr = gguf.GGUFReader(dspark_ref)
    ref_norm = next(t for t in dr.tensors if t.name == "output_norm.weight")
    bad_ref_val = tmp_path / "dspark-ref-bad-val.gguf"
    ref_raw = bytearray(dspark_ref.read_bytes())
    ref_off = int(ref_norm.data_offset)
    ref_orig = struct.unpack_from("<f", ref_raw, ref_off)[0]
    struct.pack_into("<f", ref_raw, ref_off, ref_orig + 1.0)
    bad_ref_val.write_bytes(ref_raw)
    with pytest.raises(verify.VerifyError, match="dspark-ref.*mtp.output_norm.weight"):
        verify.verify(out, check_values=False, dspark_ref=bad_ref_val)

    # 3. Dtype mismatch in standalone --dspark-ref -> verify fails
    ref_tensors_bad_dtype = []
    for t in dr.tensors:
        ttype = QT.BF16 if t.name == "output_norm.weight" else t.tensor_type
        nbytes = int(t.n_bytes) // 2 if t.name == "output_norm.weight" else int(t.n_bytes)
        ref_tensors_bad_dtype.append((t.name, ttype, tuple(int(x) for x in t.shape), nbytes))
    bad_ref_dtype = tmp_path / "dspark-ref-bad-dtype.gguf"
    gguf_io.write_portable_header(bad_ref_dtype, [("general.architecture", VT.STRING, "dflash")], ref_tensors_bad_dtype)
    with pytest.raises(verify.VerifyError, match="dspark-ref.*type"):
        verify.verify(out, check_values=False, dspark_ref=bad_ref_dtype)

    # 4. Shape mismatch in standalone --dspark-ref -> verify fails
    ref_tensors_bad_shape = []
    for t in dr.tensors:
        ne = (int(t.shape[0]) + 1,) if t.name == "output_norm.weight" else tuple(int(x) for x in t.shape)
        nbytes = int(t.n_bytes) + 4 if t.name == "output_norm.weight" else int(t.n_bytes)
        ref_tensors_bad_shape.append((t.name, t.tensor_type, ne, nbytes))
    bad_ref_shape = tmp_path / "dspark-ref-bad-shape.gguf"
    gguf_io.write_portable_header(bad_ref_shape, [("general.architecture", VT.STRING, "dflash")], ref_tensors_bad_shape)
    with pytest.raises(verify.VerifyError, match="dspark-ref.*shape"):
        verify.verify(out, check_values=False, dspark_ref=bad_ref_shape)
