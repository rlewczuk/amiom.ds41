# SPDX-License-Identifier: Apache-2.0
"""Token 13-gram overlap checker (zero torch dependency; uses numpy if available, stdlib fallback otherwise)."""

from array import array
from collections.abc import Sequence
from pathlib import Path
import struct

try:
    import numpy as _np
except ImportError:  # pragma: no cover - stdlib fallback for minimal hosts
    _np = None

GRAM = 13
_P_INT = 0x9E3779B97F4A7C15
_MASK64 = (1 << 64) - 1


def load_u32(path: Path | str):
    """Load a binary uint32 token ID file (`calibration/ids.u32`)."""
    p = Path(path)
    if _np is not None:
        return _np.fromfile(str(p), dtype=_np.uint32)
    raw = p.read_bytes()
    arr = array("I")
    arr.frombytes(raw)
    return arr


def _member_np(values, sorted_set):
    if not len(sorted_set):
        return _np.zeros(len(values), dtype=bool)
    i = _np.minimum(_np.searchsorted(sorted_set, values), len(sorted_set) - 1)
    return sorted_set[i] == values


class Grams:
    """Exact token n-gram index using u64 rolling hashes + exact byte-window verification."""

    def __init__(self, texts: Sequence, gram: int = GRAM):
        self.gram = gram
        if _np is not None:
            arrs = [_np.asarray(t, dtype=_np.uint32) for t in texts]
            self._exact: set[bytes] = {g for ids in arrs for g in self._windows_np(ids)}
            hashed = [self._hash_np(ids) for ids in arrs if len(ids) >= gram]
            self._hashes = _np.unique(_np.concatenate(hashed)) if hashed else _np.zeros(0, dtype=_np.uint64)
            self._hash_set = None
        else:
            self._exact = set()
            self._hash_set: set[int] = set()
            self._hashes = None
            for ids in texts:
                seq = list(ids)
                for i in range(len(seq) - gram + 1):
                    w = seq[i : i + gram]
                    self._exact.add(struct.pack(f"<{gram}I", *w))
                    self._hash_set.add(self._hash_py(w))

    def _hash_np(self, ids):
        n = len(ids) - self.gram + 1
        if n <= 0:
            return _np.zeros(0, dtype=_np.uint64)
        x = ids.astype(_np.uint64)
        h = _np.zeros(n, dtype=_np.uint64)
        p = _np.uint64(_P_INT)
        for j in range(self.gram):
            h = h * p + x[j : j + n]
        return h

    def _windows_np(self, ids) -> list[bytes]:
        return [ids[i : i + self.gram].tobytes() for i in range(len(ids) - self.gram + 1)]

    @staticmethod
    def _hash_py(window: list[int]) -> int:
        h = 0
        for v in window:
            h = ((h * _P_INT) + v) & _MASK64
        return h

    def positions(self, ids: Sequence) -> list[int]:
        """Sorted start indices in `ids` where a `gram`-window matches the indexed set."""
        if len(ids) < self.gram:
            return []
        if _np is not None:
            arr = _np.asarray(ids, dtype=_np.uint32)
            hits = _np.flatnonzero(_member_np(self._hash_np(arr), self._hashes))
            return [int(i) for i in hits if arr[i : i + self.gram].tobytes() in self._exact]
        seq = list(ids)
        out: list[int] = []
        assert self._hash_set is not None
        for i in range(len(seq) - self.gram + 1):
            w = seq[i : i + self.gram]
            if self._hash_py(w) in self._hash_set:
                if struct.pack(f"<{self.gram}I", *w) in self._exact:
                    out.append(i)
        return out

    def shared(self, ids: Sequence) -> set[bytes]:
        """Set of exact byte-encoded n-grams shared between `ids` and the indexed set."""
        if _np is not None:
            arr = _np.asarray(ids, dtype=_np.uint32)
            return {arr[i : i + self.gram].tobytes() for i in self.positions(arr)}
        seq = list(ids)
        return {struct.pack(f"<{self.gram}I", *seq[i : i + self.gram]) for i in self.positions(seq)}
