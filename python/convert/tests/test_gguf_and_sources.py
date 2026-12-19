# SPDX-License-Identifier: Apache-2.0
"""Tests for Step 1 seams: config, Checkpoint, gguf_io, pure-numpy Engram hash tables, and journal."""

import struct
from pathlib import Path

import gguf
import numpy as np
import pytest

from amiom_convert import engram, gguf_io, journal
from amiom_convert.config import load_config
from amiom_convert.sources import Checkpoint, SourceError
from tests.synthetic import save_safetensors, tiny_1214_args, write_tiny_1214_checkpoint

QT = gguf.GGMLQuantizationType
VT = gguf.GGUFValueType


def test_checkpoint_loads_config_and_reads_slices(tmp_path: Path) -> None:
    ckpt_dir = write_tiny_1214_checkpoint(tmp_path / "ckpt")
    args = load_config(ckpt_dir)
    assert args == tiny_1214_args()
    assert args.n_mtp_layers == 3
    assert args.dspark_n_routed_experts == 2

    ckpt = Checkpoint(ckpt_dir)
    assert "embed.weight" in ckpt.tensors
    assert "mtp.2.markov_head.embed.weight" in ckpt.tensors
    assert "vision.patch_embed.proj.weight" in ckpt.tensors

    full = ckpt.read("embed.weight")
    assert full.shape == (args.vocab_size, args.dim * 2)
    sub = ckpt.read("embed.weight", rows=range(3, 7))
    assert sub.shape == (4, args.dim * 2)
    assert np.array_equal(sub, full[3:7])


def test_checkpoint_rejects_mismatched_index(tmp_path: Path) -> None:
    root = tmp_path / "bad"
    root.mkdir()
    save_safetensors({"a": ("F32", (4,), np.zeros(4, dtype="<f4").tobytes())}, root / "s1.safetensors")
    (root / "model.safetensors.index.json").write_text('{"weight_map": {"a": "s1.safetensors", "b": "s1.safetensors"}}')
    with pytest.raises(SourceError, match="lacks b"):
        Checkpoint(root)


def test_portable_header_alignment_and_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "test.gguf"
    kvs = [
        ("general.architecture", VT.STRING, "deepseek41"),
        ("deepseek41.block_count", VT.UINT32, 4),
        ("deepseek41.empty", VT.ARRAY, [], VT.INT32),
    ]
    tensors = [
        ("t0", QT.F32, (8,), 32),
        ("t1", QT.BF16, (16, 4), 128),
    ]
    data_off, expected_offsets, expected_size = gguf_io.portable_layout(kvs, tensors)
    assert data_off % gguf_io.ALIGNMENT == 0
    offsets = gguf_io.write_portable_header(out, kvs, tensors)
    assert offsets == expected_offsets
    assert out.stat().st_size == expected_size
    assert all(off % gguf_io.ALIGNMENT == 0 for off in offsets)

    reader = gguf.GGUFReader(out)
    assert reader.get_field("general.architecture").contents() == "deepseek41"
    assert int(reader.get_field("general.alignment").contents()) == 4096
    assert [t.name for t in reader.tensors] == ["t0", "t1"]
    assert [int(t.data_offset) for t in reader.tensors] == offsets


def test_shard_paths_formatting(tmp_path: Path) -> None:
    out = tmp_path / "model.gguf"
    assert gguf_io.shard_paths(out, 1) == [out]
    assert gguf_io.shard_paths(out, 3) == [
        tmp_path / "model-00001-of-00003.gguf",
        tmp_path / "model-00002-of-00003.gguf",
        tmp_path / "model-00003-of-00003.gguf",
    ]


def test_engram_hash_tables_pure_numpy(tmp_path: Path) -> None:
    ckpt_dir = write_tiny_1214_checkpoint(tmp_path / "ckpt")
    args = load_config(ckpt_dir)
    tables = engram.hash_tables(ckpt_dir, args)
    assert tuple(tables.keys()) == engram.HASH_TABLES

    tt, ne, raw = tables["engram_token_map.weight"]
    assert tt == QT.I32 and ne == (args.vocab_size,)
    token_map = np.frombuffer(raw, dtype="<i4")
    assert len(token_map) == args.vocab_size
    assert int(token_map.max()) + 1 == args.engram_compressed_vocab_size

    # "the", "The", "THE", "Ġthe" must normalize to the same compressed token ID, distinct from "th"
    import tokenizers

    tok = tokenizers.Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))
    variant_ids = [tok.token_to_id(t) for t in ("the", "The", "THE", "Ġthe")]
    assert all(tid is not None for tid in variant_ids)
    assert len(set(variant_ids)) == 4
    compressed_variants = {int(token_map[tid]) for tid in variant_ids}
    assert len(compressed_variants) == 1
    th_id = tok.token_to_id("th")
    assert th_id is not None
    assert int(token_map[th_id]) not in compressed_variants

    tt_p, ne_p, raw_p = tables["engram_primes.weight"]
    assert tt_p == QT.I64 and ne_p == (2, 2)
    primes = np.frombuffer(raw_p, dtype="<i8").reshape(2, 2)
    assert primes.tolist() == [[17, 19], [23, 29]]

    tt_o, ne_o, raw_o = tables["engram_offsets.weight"]
    assert tt_o == QT.I64 and ne_o == (2, 2)
    offsets = np.frombuffer(raw_o, dtype="<i8").reshape(2, 2)
    assert offsets.tolist() == [[0, 17], [0, 23]]

    tt_m, ne_m, raw_m = tables["engram_multipliers.weight"]
    assert tt_m == QT.I64 and ne_m == (2, 2)
    mults = np.frombuffer(raw_m, dtype="<i8")
    assert (mults % 2 == 1).all()


def test_journal_write_read_and_torn_tail(tmp_path: Path) -> None:
    jpath = tmp_path / ".test.journal"
    plan_hash = "0123456789abcdef0123456789abcdef"
    digest = bytes.fromhex("fedcba9876543210fedcba9876543210")
    journal.rewrite(jpath, plan_hash, [])
    with journal.Writer(jpath) as w:
        w.append(journal.Header("m-00001-of-00002.gguf"))
        w.append(journal.Tensor("m-00001-of-00002.gguf", 0, "token_embd.weight", digest))

    j = journal.read(jpath)
    assert j.plan_hash == plan_hash
    assert not j.torn
    assert len(j.lines) == 2

    # Simulate a crash tearing the final line
    with open(jpath, "ab") as f:
        f.write(b"tensor m-00001-of-00002.gguf 1 output.wei")
    j2 = journal.read(jpath)
    assert j2.torn
    assert len(j2.lines) == 2
    journal.cut_torn(jpath, j2)
    j3 = journal.read(jpath)
    assert not j3.torn
    assert len(j3.lines) == 2

    # Non-final corrupt line is a hard error
    with open(jpath, "ab") as f:
        f.write(b"bogus\nheader m-00002-of-00002.gguf\n")
    with pytest.raises(journal.JournalError, match="line 4"):
        journal.read(jpath)


def test_pieced_xxh3_128_matches_file(tmp_path: Path) -> None:
    p = tmp_path / "blob.bin"
    payload = struct.pack("<8I", *range(8))
    p.write_bytes(payload)
    assert gguf_io.cs(payload) == gguf_io.cs_file(p)
    assert gguf_io.cs(payload[4:20]) == gguf_io.cs_file(p, offset=4, size=16)
