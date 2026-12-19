# SPDX-License-Identifier: Apache-2.0
"""Tests for Step 4 seam: amiom-convert stage-check (full/runtime profiles, perms, SHA256SUMS, headroom)."""

import hashlib
import os
from pathlib import Path

import pytest

from amiom_convert import cli, stage


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unlock_tree(root: Path) -> None:
    if not root.exists():
        return
    for dirpath, _dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o755)
        for fn in filenames:
            os.chmod(Path(dirpath) / fn, 0o644)


def _make_staged_models(root: Path, *, profile: str) -> Path:
    """Create a minimal staged models directory matching full or runtime profile."""
    models = root / "models"
    files: dict[str, bytes] = {
        "deepseek-v4.1-flash-1214-mxfp4/deepseek-v4.1-flash-1214-mxfp4-00001-of-00003.gguf": b"shard1",
        "deepseek-v4.1-flash-1214-mxfp4/deepseek-v4.1-flash-1214-mxfp4-00002-of-00003.gguf": b"shard2",
        "deepseek-v4.1-flash-1214-mxfp4/deepseek-v4.1-flash-1214-mxfp4-00003-of-00003.gguf": b"shard3",
        "engram/deepseek-v4.1-flash-1214-engram-fp8.gguf": b"engram_data",
        "dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf": b"dspark_bf16",
    }
    n_iq3 = 7 if profile == "full" else 6
    for i in range(1, n_iq3 + 1):
        files[f"unsloth-ud-iq3-xxs/DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS-{i:05d}-of-00007.gguf"] = f"iq3_{i}".encode()
    if profile == "full":
        files["dspark/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"] = b"dspark_q8"

    lines = []
    for rel, content in sorted(files.items()):
        p = models / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        lines.append(f"{_sha256(p)}  {rel}\n")
    (models / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")

    # Lock files 0444 and dirs 0555 (bottom-up)
    for dirpath, _dirnames, filenames in os.walk(models, topdown=False):
        for fn in filenames:
            os.chmod(Path(dirpath) / fn, 0o444)
        os.chmod(dirpath, 0o555)
    return models


def test_stage_check_full_and_runtime_with_compare_sums(tmp_path: Path) -> None:
    gpu4_models = _make_staged_models(tmp_path / "gpu4", profile="full")
    gpu3_models = _make_staged_models(tmp_path / "gpu3", profile="runtime")
    try:
        res_full = stage.stage_check(gpu4_models, profile="full", verify_sha256=True, min_free_gib=0.0)
        assert res_full.file_count == 13  # 3 native + 1 engram + 7 iq3 + 2 dspark

        res_rt = stage.stage_check(
            gpu3_models,
            profile="runtime",
            verify_sha256=True,
            compare_sums=gpu4_models / "SHA256SUMS",
            min_free_gib=0.0,
        )
        assert res_rt.file_count == 11  # 3 native + 1 engram + 6 iq3 + 1 dspark

        assert cli.main(["stage-check", "--profile", "full", "--verify-sha256", str(gpu4_models)]) == 0
    finally:
        _unlock_tree(gpu4_models)
        _unlock_tree(gpu3_models)


def test_stage_check_catches_perms_leftovers_shard7_and_mismatch(tmp_path: Path) -> None:
    models = _make_staged_models(tmp_path / "bad_perm", profile="runtime")
    try:
        # Writable file must fail
        os.chmod(models, 0o755)
        os.chmod(models / "SHA256SUMS", 0o644)
        with pytest.raises(stage.StageError, match="permission|writable|0444|0555"):
            stage.stage_check(models, profile="runtime")

        # Leftover journal file must fail
        os.chmod(models / "SHA256SUMS", 0o444)
        (models / ".leftover.journal").write_text("x")
        os.chmod(models / ".leftover.journal", 0o444)
        os.chmod(models, 0o555)
        with pytest.raises(stage.StageError, match="leftover|temp|journal"):
            stage.stage_check(models, profile="runtime")
    finally:
        _unlock_tree(models)

    # Runtime profile must reject shard 7 if present
    models_rt = _make_staged_models(tmp_path / "bad_rt", profile="full")
    try:
        with pytest.raises(stage.StageError, match="00007-of-00007"):
            stage.stage_check(models_rt, profile="runtime")
    finally:
        _unlock_tree(models_rt)

    # Unreachable free space threshold must fail
    models_ok = _make_staged_models(tmp_path / "ok", profile="runtime")
    try:
        with pytest.raises(stage.StageError, match="free"):
            stage.stage_check(models_ok, profile="runtime", min_free_gib=1e9)
    finally:
        _unlock_tree(models_ok)


def _relock_with_sums(models: Path) -> None:
    """Recompute SHA256SUMS for all staged files under `models` and lock 0444/0555."""
    lines = []
    for dirpath, _dirnames, filenames in os.walk(models):
        for fn in sorted(filenames):
            if fn == "SHA256SUMS":
                continue
            p = Path(dirpath) / fn
            rel = p.relative_to(models).as_posix()
            lines.append(f"{_sha256(p)}  {rel}\n")
    (models / "SHA256SUMS").write_text("".join(sorted(lines, key=lambda s: s.split("  ", 1)[1])), encoding="utf-8")
    for dirpath, _dirnames, filenames in os.walk(models, topdown=False):
        for fn in filenames:
            os.chmod(Path(dirpath) / fn, 0o444)
        os.chmod(dirpath, 0o555)


def test_stage_check_rejects_incomplete_native_shards_and_extraneous_files(tmp_path: Path) -> None:
    # 1. Missing shard 2 of 3 from disk and SHA256SUMS must fail
    missing_shard = _make_staged_models(tmp_path / "missing_shard", profile="runtime")
    try:
        _unlock_tree(missing_shard)
        (
            missing_shard
            / "deepseek-v4.1-flash-1214-mxfp4"
            / "deepseek-v4.1-flash-1214-mxfp4-00002-of-00003.gguf"
        ).unlink()
        _relock_with_sums(missing_shard)
        with pytest.raises(stage.StageError, match="00002-of-00003"):
            stage.stage_check(missing_shard, profile="runtime", verify_sha256=True)
    finally:
        _unlock_tree(missing_shard)

    # 2. Extraneous dspark-Q8_0 in runtime profile (even when listed in SHA256SUMS) must fail
    extra_q8 = _make_staged_models(tmp_path / "extra_q8", profile="runtime")
    try:
        _unlock_tree(extra_q8)
        (extra_q8 / "dspark" / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf").write_bytes(b"dspark_q8")
        _relock_with_sums(extra_q8)
        with pytest.raises(stage.StageError, match="Q8_0|unexpected"):
            stage.stage_check(extra_q8, profile="runtime", verify_sha256=True)
    finally:
        _unlock_tree(extra_q8)

    # 3. Extraneous file in full profile must also fail
    extra_full = _make_staged_models(tmp_path / "extra_full", profile="full")
    try:
        _unlock_tree(extra_full)
        (extra_full / "dspark" / "stray.gguf").write_bytes(b"stray")
        _relock_with_sums(extra_full)
        with pytest.raises(stage.StageError, match="stray.gguf|unexpected"):
            stage.stage_check(extra_full, profile="full")
    finally:
        _unlock_tree(extra_full)


def test_stage_check_catches_sha256_corruption_and_compare_sums_mismatch(tmp_path: Path) -> None:
    gpu4_models = _make_staged_models(tmp_path / "gpu4", profile="full")
    gpu3_models = _make_staged_models(tmp_path / "gpu3", profile="runtime")
    try:
        # Corrupt a file payload without updating SHA256SUMS -> verify_sha256 must fail
        _unlock_tree(gpu3_models)
        target = gpu3_models / "engram" / "deepseek-v4.1-flash-1214-engram-fp8.gguf"
        target.write_bytes(b"corrupted_engram_data")
        for dirpath, _dirnames, filenames in os.walk(gpu3_models, topdown=False):
            for fn in filenames:
                os.chmod(Path(dirpath) / fn, 0o444)
            os.chmod(dirpath, 0o555)
        with pytest.raises(stage.StageError, match="sha256 mismatch"):
            stage.stage_check(gpu3_models, profile="runtime", verify_sha256=True)

        # Update gpu3 SHA256SUMS to match the corrupted bytes -> verify_sha256 passes, compare_sums must fail
        _unlock_tree(gpu3_models)
        _relock_with_sums(gpu3_models)
        stage.stage_check(gpu3_models, profile="runtime", verify_sha256=True)
        with pytest.raises(stage.StageError, match="compare-sums"):
            stage.stage_check(
                gpu3_models,
                profile="runtime",
                verify_sha256=True,
                compare_sums=gpu4_models / "SHA256SUMS",
            )
    finally:
        _unlock_tree(gpu4_models)
        _unlock_tree(gpu3_models)
