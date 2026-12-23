# SPDX-License-Identifier: Apache-2.0
"""Quiet-machine gate and cold-cache hygiene for gpu3/gpu4 (AMD Threadripper PRO 3945WX).

Quiet-machine thresholds (docs/TESTING_MANUAL.md):
  - 1-minute load average < 12.0 (12 physical cores)
  - /proc/pressure/io full avg60 < 5.0
  - No competing busy build/test/engine processes
"""

from __future__ import annotations

import datetime
import fnmatch
import os
import re
import stat
import sys as _sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

LOAD1_MAX = 12.0
IO_FULL_AVG60_MAX = 5.0

PROGRAMS = frozenset(
    (
        "amiom amiom-server amiom-eval device-run quickcheck fullcheck ctest pytest ninja "
        "cc1plus clang++ amdclang++ hipcc g++ c++ amiom-convert apt-get dpkg"
    ).split()
)
INTERPRETERS = frozenset(("sh", "bash", "env"))
WRAPPERS = frozenset(
    "sh bash uv python python3 amiom-eval device-run quickcheck fullcheck ctest flock sleep timeout".split()
)
ARGS_MAX = 160
GATE_LIMIT_S = 1800.0
GATE_POLL_S = 30.0
WAIT_LINE_S = 300.0

_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")


class Check(NamedTuple):
    quiet: bool
    state: dict
    busy: list[str]


class GateTimeout(Exception):
    """Raised when the machine stays busy past the quiet gate timeout."""

    def __init__(self, waited_s: float, state: dict, busy: list[str]):
        super().__init__(f"gate_timeout: machine not quiet after {waited_s:.0f} s ({_describe(state, busy)})")
        self.waited_s = waited_s
        self.state = state
        self.busy = busy


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _describe(state: dict, busy: list[str]) -> str:
    return (
        f"load1 {_number(state.get('load1'))}, io full avg60 {_number(state.get('io_full_avg60'))}, "
        f"busy: {busy[0] if busy else 'none'}"
    )


def _read_load1(proc: Path) -> float | None:
    try:
        return float((proc / "loadavg").read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _read_io_full(proc: Path) -> tuple[float | None, float | None]:
    try:
        lines = (proc / "pressure" / "io").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None, None
    for line in lines:
        kind, *fields = line.split()
        if kind == "full":
            try:
                values = dict(f.split("=", 1) for f in fields)
                return float(values["avg10"]), float(values["avg60"])
            except (KeyError, ValueError):
                return None, None
    return None, None


def _read_meminfo(proc: Path) -> dict[str, int] | None:
    try:
        lines = (proc / "meminfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    fields: dict[str, int] = {}
    for line in lines:
        key, _, value = line.partition(":")
        parts = value.split()
        try:
            fields[key.strip()] = int(parts[0]) * (1024 if parts[1:] == ["kB"] else 1)
        except (ValueError, IndexError):
            continue
    return fields


def _read_cpu_model(proc: Path) -> str | None:
    try:
        lines = (proc / "cpuinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        key, _, value = line.partition(":")
        if key.strip() == "model name":
            return value.strip()
    return None


def _read_nvme_temps(sys: Path) -> dict[str, float] | None:
    root = sys / "class" / "nvme"
    if not root.is_dir():
        return None
    temps: dict[str, float] = {}
    for path in sorted(root.glob("nvme*/hwmon*/temp1_input")):
        try:
            temps.setdefault(path.parent.parent.name, int(path.read_text(encoding="utf-8")) / 1000.0)
        except (OSError, ValueError):
            continue
    return dict(sorted(temps.items()))


def machine_state(proc: Path = Path("/proc"), sys: Path = Path("/sys")) -> dict:
    """Snapshot host telemetry (time, load1, io_full_avg10/60, cached bytes, nvme temps, cpu, ram_gib)."""
    avg10, avg60 = _read_io_full(proc)
    mem = _read_meminfo(proc) or {}
    mem_total = mem.get("MemTotal")
    return {
        "time": datetime.datetime.now().astimezone().replace(microsecond=0).isoformat(),
        "load1": _read_load1(proc),
        "io_full_avg10": avg10,
        "io_full_avg60": avg60,
        "cached": mem.get("Cached"),
        "nvme_temp_c": _read_nvme_temps(sys),
        "cpu": _read_cpu_model(proc),
        "ram_gib": round(mem_total / (1024**3), 1) if mem_total is not None else None,
    }


def gguf_shards(path: Path | str) -> list[Path]:
    """Return all existing split GGUF shards for `path`, or `[Path(path)]` for single files."""
    p = Path(path)
    m = _SHARD_RE.match(p.name)
    if m:
        stem = m.group("stem")
        count = int(m.group("count"))
        shards = [p.parent / f"{stem}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
        existing = [s for s in shards if s.exists()]
        return existing if existing else [p]
    return [p]


def _fadvise_one(path: Path | str, seen: set[tuple[int, int]]) -> int | None:
    try:
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) in seen:
            return None
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        return None
    finally:
        os.close(fd)
    seen.add((st.st_dev, st.st_ino))
    return st.st_size


def fadvise_files(targets: Iterable[Path | str]) -> tuple[int, int]:
    """Run POSIX_FADV_DONTNEED on every regular file in `targets` (walking directories), deduplicated by inode."""
    seen: set[tuple[int, int]] = set()
    files = nbytes = 0
    for target in targets:
        p = Path(target)
        if p.is_dir():
            for top, _, names in os.walk(p, followlinks=False):
                for name in names:
                    sz = _fadvise_one(os.path.join(top, name), seen)
                    if sz is not None:
                        files += 1
                        nbytes += sz
        else:
            sz = _fadvise_one(p, seen)
            if sz is not None:
                files += 1
                nbytes += sz
    return files, nbytes


def collect_model_targets(
    *,
    model: Path | str | None = None,
    engram_file: Path | str | None = None,
    drafter: Path | str | None = None,
) -> list[Path]:
    """Expand --model, --engram-file, and file-path --drafter into GGUF shard paths."""
    targets: list[Path] = []
    if model:
        targets.extend(gguf_shards(model))
    if engram_file:
        targets.extend(gguf_shards(engram_file))
    if drafter and str(drafter) not in ("embedded", "off"):
        targets.extend(gguf_shards(drafter))
    return targets


def drop_model_caches(
    *,
    model: Path | str | None = None,
    engram_file: Path | str | None = None,
    drafter: Path | str | None = None,
) -> tuple[int, int]:
    """Drop page cache via POSIX_FADV_DONTNEED for all model, engram, and file-based drafter shards."""
    return fadvise_files(collect_model_targets(model=model, engram_file=engram_file, drafter=drafter))


class _Proc(NamedTuple):
    argv: list[str]
    state: str
    ppid: int
    comm: str


def _read_proc(d: Path) -> _Proc | None:
    try:
        argv = (d / "cmdline").read_bytes().decode(errors="replace").split("\0")
        if argv and argv[-1] == "":
            argv.pop()
        if not argv:
            return None
        fields = (d / "stat").read_text(encoding="utf-8").rpartition(")")[2].split()
        comm = (d / "comm").read_text(encoding="utf-8").rstrip("\n")
        return _Proc(argv, fields[0], int(fields[1]), comm)
    except (OSError, ValueError, IndexError):
        return None


def _candidate(argv: list[str]) -> bool:
    if any(part.startswith("build") for part in Path(argv[0]).parent.parts):
        return True
    name = os.path.basename(argv[0])
    if name == "cmake" and argv[1:2] == ["--build"]:
        return True
    if (name in INTERPRETERS or fnmatch.fnmatch(name, "python*")) and len(argv) > 1:
        name = os.path.basename(argv[1])
    return name in PROGRAMS


def _tree(pid: int, children: dict[int, list[int]]) -> list[int]:
    out: list[int] = []
    todo = [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(children.get(p, ()))
    return out


def check(proc: Path = Path("/proc"), sys: Path = Path("/sys"), pid: int | None = None) -> Check:
    """Evaluate the gpu3/gpu4 quiet gate once."""
    pid = os.getpid() if pid is None else pid
    procs: dict[int, _Proc] = {}
    try:
        entries = list(proc.iterdir())
    except OSError:
        entries = []
    for d in entries:
        if d.name.isdigit() and (p := _read_proc(d)) is not None:
            procs[int(d.name)] = p
    children: dict[int, list[int]] = {}
    for p, info in procs.items():
        children.setdefault(info.ppid, []).append(p)
    excluded = set(_tree(pid, children))
    up = procs[pid].ppid if pid in procs else 0
    while up > 1 and up not in excluded:
        excluded.add(up)
        up = procs[up].ppid if up in procs else 0
    busy: list[str] = []
    for p in sorted(procs):
        info = procs[p]
        if p in excluded or not _candidate(info.argv):
            continue
        tree = [procs[q] for q in _tree(p, children) if q in procs]
        if all(q.state not in ("R", "D") and q.comm in WRAPPERS for q in tree):
            continue
        busy.append(f"{p} {' '.join(info.argv)[:ARGS_MAX]}")
    state = machine_state(proc, sys)
    load1, avg60 = state["load1"], state["io_full_avg60"]
    quiet = (
        load1 is not None
        and load1 < LOAD1_MAX
        and avg60 is not None
        and avg60 < IO_FULL_AVG60_MAX
        and not busy
    )
    return Check(quiet, state, busy)


def prepare(
    targets: Iterable[Path | str],
    *,
    limit_s: float | None = None,
    poll_s: float | None = None,
    proc: Path = Path("/proc"),
    sys: Path = Path("/sys"),
) -> dict:
    """Wait until quiet (or raise GateTimeout), drop page cache on `targets`, and return start machine_state."""
    limit_s = GATE_LIMIT_S if limit_s is None else limit_s
    poll_s = GATE_POLL_S if poll_s is None else poll_s
    t0 = time.monotonic()
    last_line: float | None = None
    while True:
        c = check(proc, sys)
        waited = time.monotonic() - t0
        if c.quiet:
            break
        if waited >= limit_s:
            raise GateTimeout(waited, c.state, c.busy)
        if last_line is None or waited - last_line >= WAIT_LINE_S:
            print(f"amiom-eval: gate: waiting ({_describe(c.state, c.busy)})", file=_sys.stderr, flush=True)
            last_line = waited
        time.sleep(min(poll_s, max(0.0, limit_s - waited)))
    files, nbytes = fadvise_files(targets)
    return machine_state(proc, sys) | {
        "cold": True,
        "gate_wait_s": round(waited, 3),
        "fadvised_files": files,
        "fadvised_bytes": nbytes,
    }
