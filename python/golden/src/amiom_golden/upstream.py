# SPDX-License-Identifier: Apache-2.0
"""Pinned SHA-256 checksums for DeepSeek-V4.1-Flash-1214 upstream files."""

import hashlib
from collections.abc import Mapping
from pathlib import Path

DEFAULT_CHECKPOINT_DIR = Path("/nfs/s02/deepseek-v41-flash/deepseek-ai/DeepSeek-V4.1-Flash-1214")

# Verified on gpu4 against /nfs/s02/deepseek-v41-flash/deepseek-ai/DeepSeek-V4.1-Flash-1214
PINS: dict[str, str] = {
    "inference/model.py": "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d",
    "inference/kernel.py": "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455",
    "inference/engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
    "inference/convert.py": "035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76",
    "inference/config.json": "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809",
    "encoding/encoding.py": "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    "model.safetensors.index.json": "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e",
}


class UpstreamMismatch(RuntimeError):
    """Raised when an upstream 1214 checkpoint file is missing or its SHA-256 differs from PINS."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check(
    checkpoint_dir: Path | str = DEFAULT_CHECKPOINT_DIR,
    *,
    files: tuple[str, ...] | None = None,
    pins: Mapping[str, str] = PINS,
) -> dict[str, str]:
    """Verify SHA-256 of pinned upstream files in `checkpoint_dir`; return `{rel: sha256}`."""
    root = Path(checkpoint_dir)
    wanted = tuple(pins.keys()) if files is None else files
    verified: dict[str, str] = {}
    problems: list[str] = []
    for rel in wanted:
        if rel not in pins:
            raise KeyError(f"unpinned upstream file {rel!r}")
        path = root / rel
        if not path.is_file():
            problems.append(f"{rel}: missing ({path})")
            continue
        actual = sha256_file(path)
        if actual != pins[rel]:
            problems.append(f"{rel}: sha256 {actual}, expected {pins[rel]}")
            continue
        verified[rel] = actual
    if problems:
        raise UpstreamMismatch(f"{root}:\n  " + "\n  ".join(problems))
    return verified
