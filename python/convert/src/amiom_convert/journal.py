# SPDX-License-Identifier: Apache-2.0
"""Crash-safe text build journal (plan hash on line 1, one line per completed header or tensor)."""

import dataclasses
import os
import re
import time
from pathlib import Path

NAME = ".amiom-convert.journal"
MAGIC = "amiom-convert-journal"
VERSION = 1
SYNC_SECONDS = 1.0


class JournalError(ValueError):
    """The journal cannot be read: names the file and the offending line."""


@dataclasses.dataclass(frozen=True)
class Header:
    file: str

    @property
    def key(self) -> tuple:
        return ("header", self.file)

    def text(self) -> str:
        return f"header {self.file}"


@dataclasses.dataclass(frozen=True)
class Tensor:
    file: str
    index: int
    name: str
    digest: bytes

    @property
    def key(self) -> tuple:
        return ("tensor", self.file, self.name)

    def text(self) -> str:
        return f"tensor {self.file} {self.index} {self.name} {self.digest.hex()}"


Line = Header | Tensor

_WORD = r"[^\s]+"
_HEX = r"[0-9a-f]{32}"
_PATTERNS = (
    (re.compile(rf"header ({_WORD})"), lambda m: Header(m[1])),
    (
        re.compile(rf"tensor ({_WORD}) (\d+) ({_WORD}) ({_HEX})"),
        lambda m: Tensor(m[1], int(m[2]), m[3], bytes.fromhex(m[4])),
    ),
)
_FIRST = re.compile(rf"{MAGIC} (\d+) ({_HEX})")


def _parse(text: str) -> Line | None:
    for pattern, make in _PATTERNS:
        if m := pattern.fullmatch(text):
            return make(m)
    return None


@dataclasses.dataclass(frozen=True)
class Journal:
    plan_hash: str
    lines: list[Line]
    torn: bool
    good_bytes: int


def _decode(raw: bytes) -> str | None:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def read(path: Path | str) -> Journal:
    """Read `path`. A torn final line is reported via `torn=True`; any other bad/duplicate line raises."""
    name = Path(path).name
    *complete, tail = Path(path).read_bytes().split(b"\n")
    raws = [(raw, True) for raw in complete] + ([(tail, False)] if tail else [])
    first = _decode(raws[0][0]) if raws and raws[0][1] else None
    m = _FIRST.fullmatch(first) if first is not None else None
    if not m:
        found = raws[0][0][:80] if raws else b""
        raise JournalError(f"{name}: line 1: expected '{MAGIC} {VERSION} <plan hash>', found {found!r}")
    if int(m[1]) != VERSION:
        raise JournalError(f"{name}: line 1: version {m[1]}, this converter knows {VERSION}")
    lines, keys, good = [], set(), len(raws[0][0]) + 1
    for number, (raw, newline) in enumerate(raws[1:], start=2):
        text = _decode(raw)
        line = _parse(text) if text is not None else None
        if line is None or not newline:
            if number == len(raws):
                return Journal(m[2], lines, True, good)
            raise JournalError(f"{name}: line {number}: cannot parse {raw[:120]!r}")
        if line.key in keys:
            raise JournalError(f"{name}: line {number}: duplicate entry for {' '.join(map(str, line.key))}")
        keys.add(line.key)
        lines.append(line)
        good += len(raw) + 1
    return Journal(m[2], lines, False, good)


def cut_torn(path: Path | str, journal: Journal) -> None:
    """Truncate `path` durably to the end of its last good line."""
    os.truncate(path, journal.good_bytes)
    fd = os.open(path, os.O_WRONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_dir(dir: Path | str) -> None:
    fd = os.open(dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def rewrite(path: Path | str, plan_hash: str, lines: list[Line]) -> None:
    """Atomically replace `path` with header + `lines` via temp file + fsync + rename."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    text = "".join(f"{x}\n" for x in (f"{MAGIC} {VERSION} {plan_hash}", *(line.text() for line in lines)))
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, text.encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    os.rename(tmp, path)
    sync_dir(path.parent)


class Writer:
    """Append-only journal writer (one os.write per line on O_APPEND, periodic fsync)."""

    def __init__(self, path: Path | str):
        self.name = Path(path).name
        self.fd = os.open(path, os.O_WRONLY | os.O_APPEND)
        self.last_sync = time.monotonic()
        self.dirty = False

    def append(self, line: Line) -> None:
        data = f"{line.text()}\n".encode()
        if os.write(self.fd, data) != len(data):
            raise OSError(f"{self.name}: short write of a {len(data)}-B line")
        self.dirty = True
        self.sync()

    def sync(self, force: bool = False) -> None:
        if self.dirty and (force or time.monotonic() - self.last_sync >= SYNC_SECONDS):
            os.fsync(self.fd)
            self.last_sync, self.dirty = time.monotonic(), False

    def close(self) -> None:
        if self.fd >= 0:
            try:
                self.sync(force=True)
            finally:
                os.close(self.fd)
                self.fd = -1

    def __enter__(self) -> "Writer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
