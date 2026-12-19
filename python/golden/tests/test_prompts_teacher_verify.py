# SPDX-License-Identifier: Apache-2.0
"""Tests for 13-gram overlap, prompts/coding-256k assembly, Teacher TSV writer, and offline verify."""

import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from amiom_golden import overlap, prompts, teacher, upstream, verify


def test_grams_13gram_positive_and_negative():
    cal = np.array(list(range(100, 140)), dtype=np.uint32)
    grams = overlap.Grams([cal], gram=13)

    # Disjoint sequence
    clean = np.array(list(range(200, 250)), dtype=np.uint32)
    assert grams.positions(clean) == []
    assert grams.shared(clean) == set()

    # 12-gram match only (not a 13-gram) -> still 0 shared 13-grams
    almost = np.array([999] + list(range(105, 117)) + [888, 777], dtype=np.uint32)
    assert grams.positions(almost) == []

    # Exact 13-gram match at index 2
    hit = np.array([500, 501] + list(range(110, 123)) + [600], dtype=np.uint32)
    assert grams.positions(hit) == [2]
    assert len(grams.shared(hit)) == 1


def test_teacher_rows_tie_breaking_and_72_field_format(tmp_path):
    # Vocabulary of 80 tokens; position 0 has ties at the top and ties at the 64th boundary
    vocab = 80
    ids = [10, 5, 1, 7]  # 3 scored positions: pos 0 -> target 5, pos 1 -> target 1 (eos), pos 2 -> target 7
    logits = torch.full((3, vocab), -10.0, dtype=torch.float32)
    # Row 0: tokens 3 and 7 tied at +5.0 (lowest id 3 must win argmax and rank before 7);
    # tokens 20..79 all tied at 0.0 -> lowest IDs must fill the remaining top-64 slots
    logits[0, 7] = 5.0
    logits[0, 3] = 5.0
    logits[0, 20:] = 0.0
    logits[0, 5] = 4.0  # target
    # Row 1: target == eos (1), argmax == 1 -> flag == 1, logp_target_no_eos == logp_target
    logits[1, 1] = 6.0
    # Row 2: normal
    logits[2, 7] = 3.0

    rows = teacher.rows_from_logits(ids, logits, eos=1, pos_offset=100)
    assert len(rows) == 3
    assert [r.pos for r in rows] == [100, 101, 102]
    assert rows[0].argmax == 3  # lowest-ID tie break
    assert rows[0].top64[0][0] == 3
    assert rows[0].top64[1][0] == 7
    assert rows[0].top64[2][0] == 5
    # Remaining 61 entries from tied 20..79 must be strictly ascending 20..79 (first 61 -> 20..79 has 60, plus 0)
    assert [i for i, _ in rows[0].top64[3:63]] == list(range(20, 80))
    assert rows[0].top64[63][0] == 0  # lowest ID among the -10.0 tie at slot 64

    tsv_path = tmp_path / "teacher.tsv"
    teacher.write_rows(tsv_path, {"seg_a": rows[:2], "seg_b": rows[2:]}, eos=1)

    lines = tsv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    for line in lines:
        fields = line.split("\t")
        assert len(fields) == 72
    # Row 1 has target == eos == argmax == 1 -> flag == 1 and field[2] == field[7]
    f1 = lines[1].split("\t")
    assert f1[0] == "101" and f1[1] == "1" and f1[3] == "1" and f1[5] == "1"
    assert f1[2] == f1[7]

    seg_meta = json.loads((tmp_path / "teacher.tsv.seg.json").read_text(encoding="utf-8"))
    assert [s["name"] for s in seg_meta["segments"]] == ["seg_a", "seg_b"]
    assert seg_meta["segments"][0]["first_line"] == 0 and seg_meta["segments"][0]["end_line"] == 2
    assert seg_meta["segments"][1]["first_line"] == 2 and seg_meta["segments"][1]["end_line"] == 3


def test_prompts_coding_256k_assembly_disjointness(tmp_path):
    # Synthetic repo with two files: one collides with calibration 13-gram, one is clean
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a_bad.cpp").write_text(" ".join(f"bad{i}" for i in range(40)) + "\n")
    (repo / "src" / "b_good.cpp").write_text(" ".join(f"good{i}" for i in range(60)) + "\n")

    # Simple deterministic whitespace tokenizer over words
    vocab: dict[str, int] = {}

    def encode(text: str) -> list[int]:
        out = []
        for w in text.split():
            if w not in vocab:
                vocab[w] = len(vocab) + 10
            out.append(vocab[w])
        return out

    bad_ids = encode((repo / "src" / "a_bad.cpp").read_text())
    cal_grams = overlap.Grams([np.array(bad_ids[:20], dtype=np.uint32)], gram=13)

    ids, used_files = prompts.assemble_coding_sample(
        repo, encode, target_tokens=30, cal_grams=cal_grams
    )
    assert len(ids) == 30
    assert used_files == ["src/b_good.cpp"]
    assert cal_grams.positions(np.array(ids, dtype=np.uint32)) == []


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """Write a minimal valid safetensors file (zero data bytes matching dtype/shape) without torch."""
    dtype_sizes = {"F32": 4, "BF16": 2, "I64": 8, "I32": 4, "BOOL": 1}
    header: dict[str, object] = {"__metadata__": {"source": "golden"}}
    offset = 0
    for name, (dt, shp) in tensors.items():
        n = dtype_sizes[dt]
        for d in shp:
            n *= d
        header[name] = {"dtype": dt, "shape": shp, "data_offsets": [offset, offset + n]}
        offset += n
    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw_hdr)))
        f.write(raw_hdr)
        f.write(b"\x00" * offset)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _lock_ro(root: Path) -> None:
    for p in sorted(root.rglob("*"), reverse=True):
        if p.name == "SHA256SUMS":
            continue
        os.chmod(p, 0o555 if p.is_dir() else 0o444)


def _write_sums(root: Path) -> None:
    lines = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            lines.append(f"{_sha256(p)}  {p.relative_to(root).as_posix()}\n")
    sums = root / "SHA256SUMS"
    if sums.exists():
        os.chmod(sums, 0o644)
    sums.write_text("".join(lines), encoding="utf-8")


def _make_valid_staged_tree(base: Path) -> Path:
    """Create a minimal staged data_dir matching all verify.py contracts."""
    # calibration/
    cal_dir = base / "calibration"
    cal_dir.mkdir(parents=True)
    cal_ids = np.arange(10000, 10200, dtype=np.uint32)
    (cal_dir / "ids.u32").write_bytes(cal_ids.tobytes())
    (cal_dir / "calibration.json").write_text('{"name":"test"}\n')
    cal_sha = _sha256(cal_dir / "calibration.json")

    # refdata/model/real-1214/
    real_root = base / "refdata" / "model" / "real-1214"
    real_root.mkdir(parents=True)
    (real_root / "prompts.json").write_text(json.dumps({"s1": {"ids": list(range(16))}}) + "\n")
    os.chmod(real_root / "prompts.json", 0o444)

    set_specs = [("s1", 16, 4), ("s2", 200, 4), ("c1", 2000, 32), ("cs1", 3800, 32), ("l1", 17000, 4)]
    dummy_layer_path = base / "_dummy_layer.safetensors"
    _write_fake_safetensors(dummy_layer_path, {"out": ("BF16", [1, 4])})
    dummy_layer_bytes = dummy_layer_path.read_bytes()
    dummy_layer_path.unlink()

    for name, n_tok, n_dec in set_specs:
        sdir = real_root / name
        sdir.mkdir(parents=True)
        (sdir / "ids.json").write_text(json.dumps({"prompt": list(range(n_tok)), "decode": [0] * (n_dec + 1)}) + "\n")
        _write_fake_safetensors(sdir / "prefill" / "top.safetensors", {"logits": ("F32", [1, 4])})
        for layer in range(40):
            if name == "l1" and layer == 20:
                _write_fake_safetensors(
                    sdir / "prefill" / "L20.safetensors",
                    {"indexer.candidates": ("BOOL", [64, 17000])},
                )
            else:
                (sdir / "prefill" / f"L{layer:02d}.safetensors").write_bytes(dummy_layer_bytes)
        for k in range(n_dec):
            ddir = sdir / "decode" / f"{k:02d}"
            _write_fake_safetensors(ddir / "top.safetensors", {"logits": ("F32", [1, 4])})
            for layer in range(40):
                (ddir / f"L{layer:02d}.safetensors").write_bytes(dummy_layer_bytes)
        manifest = {
            "set": f"model/real-1214/{name}",
            "prompt": {"name": name, "n_tokens": n_tok, "n_decode": n_dec},
            "layers": list(range(40)),
            "provenance": {"upstream_sha256": dict(upstream.PINS)},
        }
        (sdir / "manifest.json").write_text(json.dumps(manifest) + "\n")
        _lock_ro(sdir)
        os.chmod(sdir, 0o555)
    _write_sums(real_root)

    # teacher-1214/
    troot = base / "teacher-1214"
    troot.mkdir(parents=True)
    seg_names = ("code", "docs", "english", "multilingual", "agent")
    seg_ids = [{"name": s, "ids": list(range(idx * 1000, (idx + 1) * 1000))} for idx, s in enumerate(seg_names)]
    (troot / "set.ids.json").write_text(json.dumps({"version": "v1", "seg_tokens": 1000, "segments": seg_ids}) + "\n")
    fake_row = "\t".join(["0", "1", "-1.0", "1", "-1.0", "1", "-1.0", "-1.0"] + [f"{i}:-1.0" for i in range(64)]) + "\n"
    (troot / "teacher.tsv").write_text(fake_row * 4995)
    seg_entries = [
        {"name": s, "first_line": i * 999, "end_line": (i + 1) * 999, "n": 999, "ppl": 2.0, "top1": 0.5}
        for i, s in enumerate(seg_names)
    ]
    (troot / "teacher.tsv.seg.json").write_text(json.dumps({"segments": seg_entries}) + "\n")

    ids_256k = [20000 + (i % 5000) + (i // 5000) * 7 for i in range(262144)]
    (troot / "coding-256k.ids.json").write_text(
        json.dumps({"version": "v1", "n_tokens": 262144, "segments": [{"name": "coding-256k", "ids": ids_256k}]}) + "\n"
    )
    (troot / "teacher-256k.tsv").write_text(fake_row * 1024)
    (troot / "teacher-256k.tsv.seg.json").write_text(
        json.dumps({"segments": [{"name": "coding-256k", "first_line": 0, "end_line": 1024, "n": 1024, "ppl": 2.0, "top1": 0.5}]})
        + "\n"
    )
    t_manifest = {
        "provenance": {"upstream_sha256": dict(upstream.PINS)},
        "calibration_sha256": cal_sha,
        "shared_13grams": 0,
    }
    (troot / "manifest.json").write_text(json.dumps(t_manifest) + "\n")
    _lock_ro(troot)
    _write_sums(troot)
    os.chmod(troot / "SHA256SUMS", 0o444)
    os.chmod(troot, 0o555)
    return base


def test_verify_passes_on_valid_tree_and_rejects_corruptions(tmp_path):
    base = _make_valid_staged_tree(tmp_path / "data")
    summary = verify.verify_all(base)
    assert summary["shared_13grams_5k"] == 0
    assert summary["shared_13grams_256k"] == 0

    # 1. Leftover *.tmp directory fails
    tmp_dir = base / "refdata" / "model" / "real-1214" / "bad.tmp"
    tmp_dir.mkdir()
    with pytest.raises(verify.VerifyError, match="leftover"):
        verify.verify_all(base)
    tmp_dir.rmdir()

    # 2. Writable set file fails
    s1 = base / "refdata" / "model" / "real-1214" / "s1"
    os.chmod(s1, 0o755)
    os.chmod(s1 / "ids.json", 0o644)
    with pytest.raises(verify.VerifyError, match="writable"):
        verify.verify_all(base)
    # 3. Corrupt hash fails
    orig = (s1 / "ids.json").read_bytes()
    (s1 / "ids.json").write_bytes(orig + b" ")
    os.chmod(s1 / "ids.json", 0o444)
    os.chmod(s1, 0o555)
    with pytest.raises(verify.VerifyError, match="sha256"):
        verify.verify_all(base)
    os.chmod(s1, 0o755)
    os.chmod(s1 / "ids.json", 0o644)
    (s1 / "ids.json").write_bytes(orig)
    os.chmod(s1 / "ids.json", 0o444)
    os.chmod(s1, 0o555)

    # 4. Writable prompts.json fails
    real_root = base / "refdata" / "model" / "real-1214"
    os.chmod(real_root / "prompts.json", 0o644)
    with pytest.raises(verify.VerifyError, match="prompts.json.*writable"):
        verify.verify_all(base)
    os.chmod(real_root / "prompts.json", 0o444)

    # 5. Omitting a layer file from both disk and SHA256SUMS fails
    s1_dec0 = s1 / "decode" / "00"
    os.chmod(s1_dec0, 0o755)
    saved_l17 = (s1_dec0 / "L17.safetensors").read_bytes()
    (s1_dec0 / "L17.safetensors").unlink()
    os.chmod(s1_dec0, 0o555)
    _write_sums(real_root)
    with pytest.raises(verify.VerifyError, match="L17.safetensors"):
        verify.verify_all(base)
    os.chmod(s1_dec0, 0o755)
    (s1_dec0 / "L17.safetensors").write_bytes(saved_l17)
    os.chmod(s1_dec0 / "L17.safetensors", 0o444)
    os.chmod(s1_dec0, 0o555)
    _write_sums(real_root)

    # 6. Non-zero 13-gram overlap with calibration/ids.u32 fails
    cal_ids = np.array(list(range(200)), dtype=np.uint32)  # overlaps set.ids.json segment 'code' (0..999)
    (base / "calibration" / "ids.u32").write_bytes(cal_ids.tobytes())
    with pytest.raises(verify.VerifyError, match="13-gram"):
        verify.verify_all(base)
