# SPDX-License-Identifier: Apache-2.0
"""Atomic, read-only set writer and SHA256SUMS store for refdata/model/real-1214/ and teacher-1214/."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import save

from amiom_golden import upstream

SUMS = "SHA256SUMS"
MANIFEST = "manifest.json"
RAW_DTYPES = (torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.float4_e2m1fn_x2)
# Points whose semantics intentionally contain -inf (unfilled ratio-2 score_state slots, masked causal indexer scores).
ALLOW_NEG_INF = frozenset({"cache.score_state", "indexer.score"})


class IntegrityError(RuntimeError):
    pass


def _read_sums(root: Path) -> dict[str, str]:
    sums = root / SUMS
    if not sums.exists():
        return {}
    entries = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        entries[name] = digest
    return entries


def _write_sums(root: Path, entries: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f"{SUMS}.tmp"
    tmp.write_text("".join(f"{entries[name]}  {name}\n" for name in sorted(entries)), encoding="utf-8")
    os.replace(tmp, root / SUMS)


def _walk(path: Path):
    yield path
    for dirpath, dirnames, filenames in os.walk(path):
        for name in dirnames + filenames:
            yield Path(dirpath) / name


def _make_writable(path: Path) -> None:
    for p in _walk(path):
        os.chmod(p, 0o755 if p.is_dir() else 0o644)


def _check_finite(relpath: str, tensors: dict[str, torch.Tensor]) -> None:
    for name, t in tensors.items():
        if not t.is_floating_point():
            continue
        if torch.isnan(t).any() or torch.isposinf(t).any():
            raise ValueError(f"{relpath}:{name}: non-finite value (NaN or +Inf)")
        if name not in ALLOW_NEG_INF and torch.isneginf(t).any():
            raise ValueError(f"{relpath}:{name}: non-finite value (-Inf)")


def _encode(tensors: dict[str, torch.Tensor], metadata: dict[str, str], source: str):
    out, meta = {}, {**metadata, "source": source}
    for name, t in tensors.items():
        t = t.detach().cpu().contiguous()
        if t.dtype in RAW_DTYPES:
            meta[f"dtype.{name}"] = str(t.dtype).removeprefix("torch.")
            t = t.view(torch.uint8)
        out[name] = t
    return out, meta


def write_safetensors_deterministic(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str]) -> None:
    """Write a safetensors file with sorted header metadata keys so repeated runs are byte-identical."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = save({k: v.contiguous() for k, v in tensors.items()}, metadata=metadata)
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + n])
    if "__metadata__" in header:
        header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
    text = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(text) > n:
        raise ValueError(f"{path}: sorted header ({len(text)} B) larger than safetensors header ({n} B)")
    with path.open("wb") as f:
        f.write(raw[:8])
        f.write(text.ljust(n))
        f.write(memoryview(raw)[8 + n :])


class SetWriter:
    """Write a set into `<root>/<rel_dir>.tmp/`, check finiteness, rename atomically, lock 0555/0444, update SHA256SUMS."""

    def __init__(self, rel_dir: str, *, root: Path, source: str = "golden", force: bool = False):
        self.root = Path(root)
        self.rel_dir = rel_dir
        self.source = source
        self.force = force
        self.final = self.root / rel_dir
        if self.final.exists() and not force:
            raise FileExistsError(f"{self.final} exists; pass force=True to replace it")
        self.dir = self.final.with_name(self.final.name + ".tmp")
        if self.dir.exists():
            _make_writable(self.dir)
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, relpath: str, tensors: dict[str, torch.Tensor], metadata: dict[str, str]) -> None:
        _check_finite(relpath, tensors)
        encoded, meta = _encode(tensors, metadata, self.source)
        write_safetensors_deterministic(self.dir / relpath, encoded, meta)

    def add_json(self, relpath: str, obj) -> None:
        path = self.dir / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

    def finish(self, manifest: dict) -> None:
        self.add_json(MANIFEST, manifest)
        entries = {k: v for k, v in _read_sums(self.root).items() if not k.startswith(f"{self.rel_dir}/")}
        if self.final.exists():
            if not self.force:
                raise FileExistsError(f"{self.final} exists; pass force=True to replace it")
            _write_sums(self.root, entries)
            _make_writable(self.final)
            shutil.rmtree(self.final)
        os.rename(self.dir, self.final)
        for p in sorted(_walk(self.final), reverse=True):
            if p.is_dir():
                os.chmod(p, 0o555)
            else:
                os.chmod(p, 0o444)
                entries[p.relative_to(self.root).as_posix()] = upstream.sha256_file(p)
        _write_sums(self.root, entries)

    def abort(self) -> None:
        if self.dir.exists():
            _make_writable(self.dir)
            shutil.rmtree(self.dir)


def write_file(rel: str, data: bytes, *, root: Path, force: bool = False) -> None:
    """Write a single read-only (0444) file at `<root>/<rel>` and record it in `<root>/SHA256SUMS`."""
    root = Path(root)
    final = root / rel
    if final.exists() and not force:
        raise FileExistsError(f"{final} exists; pass force=True to replace it")
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(final.name + ".tmp")
    tmp.write_bytes(data)
    os.chmod(tmp, 0o444)
    if final.exists():
        os.chmod(final, 0o644)
    os.replace(tmp, final)
    entries = _read_sums(root)
    entries[rel] = upstream.sha256_file(final)
    _write_sums(root, entries)


def read_file(rel: str, *, root: Path) -> bytes:
    root = Path(root)
    expected = _read_sums(root).get(rel)
    if expected is None:
        raise IntegrityError(f"{rel}: not listed in {root / SUMS}")
    data = (root / rel).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise IntegrityError(f"{rel}: sha256 differs from {root / SUMS}")
    return data
