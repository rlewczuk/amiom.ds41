# SPDX-License-Identifier: Apache-2.0
"""Protocol 6 JSONL engine client for build/amiom with scripts/device-run wrapping."""

from __future__ import annotations

import dataclasses
import json
import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from amiom_eval.rows import Row
from amiom_eval.telemetry import read_anon_huge_pages_kb, read_proc_io, resolve_engine_pid

EXPECTED_PROTOCOL = 6


class EngineError(RuntimeError):
    """Raised when build/amiom fails to start, violates Protocol 6, or exits unexpectedly."""


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the amiom.ds41 repository root from `start`, package location, or cwd."""
    candidates: list[Path] = []
    if start is not None:
        candidates.append(Path(start).resolve())
    candidates.append(Path.cwd().resolve())
    candidates.append(Path(__file__).resolve().parents[3])
    for base in candidates:
        for d in (base, *base.parents):
            if (d / "CMakeLists.txt").is_file() and (d / "scripts" / "device-run").is_file():
                return d
    return Path.cwd().resolve()


def find_binary(name: str, explicit: Path | str | None = None, *, start: Path | None = None) -> Path:
    """Resolve `build/<name>` from an explicit path, repo root, or cwd."""
    if explicit:
        return Path(explicit)
    root = find_repo_root(start)
    candidate = root / "build" / name
    if candidate.exists():
        return candidate
    cwd_cand = Path.cwd() / "build" / name
    if cwd_cand.exists():
        return cwd_cand
    return candidate


@dataclasses.dataclass
class EngineOptions:
    engine: Path | str | None = None
    device_run: Path | str | None = None
    model: Path | str | None = None
    host_model: Path | str | None = None
    engram_file: Path | str | None = None
    drafter: str | None = None
    prefill_keep_tokens: int | None = None
    config: Path | str | None = None
    sets: list[str] = dataclasses.field(default_factory=list)
    gpus: int | str | None = None  # None or "all" or 4 -> --all-gpus; 1..3 -> --gpus N
    ram_lock: bool = True
    timeout_s: int = 3600
    startup_timeout_s: float = 600.0
    fake_backend: bool = False
    cwd: Path | str | None = None


def build_engine_argv(opts: EngineOptions) -> list[str]:
    """Build subprocess argv, wrapping non-fake runs in `scripts/device-run`."""
    engine_path = str(opts.engine) if opts.engine is not None else str(find_binary("amiom"))
    engine_argv = [engine_path]
    if opts.fake_backend:
        engine_argv.append("--fake-backend")
    if opts.config:
        engine_argv.extend(["--config", str(opts.config)])
    if opts.model and not opts.fake_backend:
        engine_argv.extend(["--model", str(opts.model)])
    if opts.host_model and not opts.fake_backend:
        engine_argv.extend(["--host-model", str(opts.host_model)])
    if opts.engram_file and not opts.fake_backend:
        engine_argv.extend(["--engram-file", str(opts.engram_file)])
    if opts.drafter is not None:
        engine_argv.extend(["--drafter", str(opts.drafter)])
    if opts.prefill_keep_tokens is not None:
        engine_argv.extend(["--prefill-keep-tokens", str(opts.prefill_keep_tokens)])
    for kv in opts.sets:
        engine_argv.extend(["--set", kv])

    if opts.fake_backend:
        return engine_argv

    device_run = (
        str(opts.device_run)
        if opts.device_run is not None
        else str(find_repo_root() / "scripts" / "device-run")
    )
    wrapper = [device_run]
    if opts.gpus is None or str(opts.gpus) == "all" or str(opts.gpus) == "4":
        wrapper.append("--all-gpus")
    else:
        wrapper.extend(["--gpus", str(opts.gpus)])
    if opts.ram_lock:
        wrapper.append("--ram")
    wrapper.extend(["--timeout", str(opts.timeout_s), "--"])
    return wrapper + engine_argv


class _RequestBucket:
    def __init__(self) -> None:
        self.tokens: list[dict[str, Any]] = []
        self.scores: list[dict[str, Any]] = []
        self.progress: list[dict[str, Any]] = []
        self.final: dict[str, Any] | None = None
        self.done = threading.Event()


class EngineClient:
    """Multiplexing Protocol 6 JSONL client for `build/amiom`."""

    def __init__(self, opts: EngineOptions) -> None:
        self.opts = opts
        self.argv = build_engine_argv(opts)
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._buckets: dict[str, _RequestBucket] = {}
        self._ready_ev = threading.Event()
        self._cache_loaded_ev = threading.Event()
        self._host_cache_loaded_ev = threading.Event()
        self._closed = False
        self._fatal_error: str | None = None

        self.config_event: dict[str, Any] | None = None
        self.ready_event: dict[str, Any] | None = None
        self.memory_ledger: dict[str, Any] | None = None
        self.cache_loaded_event: dict[str, Any] | None = None
        self.host_cache_loaded_event: dict[str, Any] | None = None
        self.diag_events: list[dict[str, Any]] = []
        self.warnings: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        self.raw_stdout: list[str] = []
        self.raw_stderr: list[str] = []

        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def start(self) -> EngineClient:
        cwd = str(self.opts.cwd) if self.opts.cwd is not None else None
        self._proc = subprocess.Popen(
            self.argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=cwd,
            start_new_session=True,
        )
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

        deadline = time.monotonic() + self.opts.startup_timeout_s
        self._await_startup_event(self._ready_ev, "ready", deadline)
        self._await_startup_event(self._cache_loaded_ev, "cache_loaded", deadline)
        self._await_startup_event(self._host_cache_loaded_ev, "host_cache_loaded", deadline)

        proto = (self.ready_event or {}).get("protocol")
        if proto != EXPECTED_PROTOCOL:
            self.close()
            raise EngineError(f"Protocol mismatch: expected {EXPECTED_PROTOCOL}, got {proto!r}")
        return self

    def _await_startup_event(self, ev: threading.Event, name: str, deadline: float) -> None:
        while not ev.is_set():
            if self._fatal_error is not None:
                self.close()
                raise EngineError(f"Engine failed before {name}: {self._fatal_error}")
            if self._proc is not None and self._proc.poll() is not None:
                self.close()
                raise EngineError(
                    f"Engine exited ({self._proc.returncode}) before {name}; stderr tail: {self.raw_stderr[-5:]}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise EngineError(f"Timed out waiting for engine event {name!r}")
            ev.wait(timeout=min(0.1, remaining))
        if self._fatal_error is not None:
            self.close()
            raise EngineError(f"Engine failed before {name}: {self._fatal_error}")

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            s = line.rstrip("\r\n")
            if not s:
                continue
            self.raw_stdout.append(s)
            try:
                msg = json.loads(s)
            except json.JSONDecodeError:
                continue
            mtype = msg.get("type")
            req_id = msg.get("id")
            if not isinstance(req_id, str):
                continue
            with self._lock:
                bucket = self._buckets.get(req_id)
            if bucket is None:
                continue
            if mtype == "token":
                bucket.tokens.append(msg)
            elif mtype == "score":
                bucket.scores.append(msg)
            elif mtype == "progress":
                bucket.progress.append(msg)
            elif mtype == "final":
                bucket.final = msg
                bucket.done.set()
        # Unblock any pending waiters if stdout closes unexpectedly
        with self._lock:
            for b in self._buckets.values():
                b.done.set()

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for line in self._proc.stderr:
            s = line.rstrip("\r\n")
            if not s:
                continue
            self.raw_stderr.append(s)
            try:
                msg = json.loads(s)
            except json.JSONDecodeError:
                continue
            mtype = msg.get("type")
            if mtype == "config":
                self.config_event = msg
            elif mtype == "memory_ledger":
                self.memory_ledger = msg
            elif mtype == "ready":
                self.ready_event = msg
                self._ready_ev.set()
            elif mtype == "cache_loaded":
                self.cache_loaded_event = msg
                self._cache_loaded_ev.set()
            elif mtype == "host_cache_loaded":
                self.host_cache_loaded_event = msg
                self._host_cache_loaded_ev.set()
            elif mtype == "diag":
                self.diag_events.append(msg)
            elif mtype == "warning":
                self.warnings.append(msg)
            elif mtype == "error":
                self.errors.append(msg)
            elif mtype == "fatal":
                self._fatal_error = f"{msg.get('code')}: {msg.get('message')}"
                self._ready_ev.set()
                self._cache_loaded_ev.set()
                self._host_cache_loaded_ev.set()

    def _send(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise EngineError("Engine is not running")
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        with self._write_lock:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()

    def submit(self, payload: dict[str, Any]) -> str:
        req_id = str(payload["id"])
        bucket = _RequestBucket()
        with self._lock:
            self._buckets[req_id] = bucket
        self._send(payload)
        return req_id

    def wait(self, req_id: str, *, timeout_s: float | None = None) -> dict[str, Any]:
        with self._lock:
            bucket = self._buckets.get(req_id)
        if bucket is None:
            raise KeyError(f"Unknown request id: {req_id}")
        limit = self.opts.timeout_s if timeout_s is None else timeout_s
        if not bucket.done.wait(timeout=limit):
            raise EngineError(f"Timed out waiting for final event of request {req_id!r}")
        with self._lock:
            self._buckets.pop(req_id, None)
        if bucket.final is None:
            raise EngineError(f"Engine closed before final event for {req_id!r}; fatal={self._fatal_error}")
        return {
            "tokens": bucket.tokens,
            "scores": bucket.scores,
            "progress": bucket.progress,
            "final": bucket.final,
        }

    def generate(
        self,
        *,
        req_id: str,
        text: str | None = None,
        tokens: Sequence[int] | None = None,
        parts: Sequence[Any] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int | None = None,
        stop: Sequence[str] | None = None,
        ignore_eos: bool = False,
        grammar: str | None = None,
        cache: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "type": "generate",
            "id": req_id,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        }
        if text is not None:
            req["text"] = text
        elif tokens is not None:
            req["tokens"] = [int(t) for t in tokens]
        elif parts is not None:
            req["parts"] = list(parts)
        else:
            raise ValueError("generate requires exactly one of text, tokens, or parts")
        if max_tokens is not None:
            req["max_tokens"] = int(max_tokens)
        if seed is not None:
            req["seed"] = int(seed)
        if stop:
            req["stop"] = list(stop)
        if ignore_eos:
            req["ignore_eos"] = True
        if grammar is not None:
            req["grammar"] = grammar
        if cache is not None:
            req["cache"] = cache
        self.submit(req)
        return self.wait(req_id, timeout_s=timeout_s)

    def score(
        self,
        *,
        req_id: str,
        tokens: Sequence[int],
        start: int = 0,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "type": "score",
            "id": req_id,
            "tokens": [int(t) for t in tokens],
        }
        if start:
            req["start"] = int(start)
        self.submit(req)
        res = self.wait(req_id, timeout_s=timeout_s)
        rows: list[Row] = []
        for s in res["scores"]:
            top = tuple((int(tid), float(lp)) for tid, lp in s["top"])
            rows.append(
                Row(
                    pos=int(s["pos"]),
                    target=int(s["target"]),
                    logp_target=float(s["logp"]),
                    argmax=int(s["argmax"]),
                    logp_argmax=float(s["logp_argmax"]),
                    logp_eos=None if s.get("logp_eos") is None else float(s["logp_eos"]),
                    top64=top,
                )
            )
        res["rows"] = rows
        return res

    def count(
        self,
        *,
        req_id: str,
        text: str | None = None,
        tokens: Sequence[int] | None = None,
        parts: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"type": "count", "id": req_id}
        if text is not None:
            req["text"] = text
        elif tokens is not None:
            req["tokens"] = [int(t) for t in tokens]
        elif parts is not None:
            req["parts"] = list(parts)
        else:
            raise ValueError("count requires text, tokens, or parts")
        self.submit(req)
        return self.wait(req_id)

    def cancel(self, req_id: str) -> None:
        self._send({"type": "cancel", "id": req_id})

    def cache_stats(self, *, req_id: str = "cache_stats") -> dict[str, Any]:
        self.submit({"type": "cache.stats", "id": req_id})
        return self.wait(req_id)

    def cache_get(self, entry: str, *, req_id: str = "cache_get") -> dict[str, Any]:
        self.submit({"type": "cache.get", "id": req_id, "entry": entry})
        return self.wait(req_id)

    def cache_put(
        self,
        entry: str,
        *,
        from_entry: str | None = None,
        ttl_s: int | None = None,
        req_id: str = "cache_put",
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"type": "cache.put", "id": req_id, "entry": entry}
        if from_entry is not None:
            req["from"] = from_entry
        if ttl_s is not None:
            req["ttl_s"] = int(ttl_s)
        self.submit(req)
        return self.wait(req_id)

    def cache_delete(self, entry: str, *, req_id: str = "cache_delete") -> dict[str, Any]:
        self.submit({"type": "cache.delete", "id": req_id, "entry": entry})
        return self.wait(req_id)

    def sample_proc(self, *, proc: Path = Path("/proc")) -> tuple[int | None, dict[str, int] | None]:
        """Sample `/proc/<pid>/smaps_rollup` AnonHugePages (kB) and `/proc/<pid>/io` of the engine process."""
        if self._proc is None:
            return None, None
        engine_name = Path(self.opts.engine).name if self.opts.engine is not None else "amiom"
        target_pid = resolve_engine_pid(self._proc.pid, proc=proc, engine_name=engine_name)
        return read_anon_huge_pages_kb(target_pid, proc=proc), read_proc_io(target_pid, proc=proc)

    def close(self) -> int | None:
        if self._closed:
            return self._proc.returncode if self._proc is not None else None
        self._closed = True
        if self._proc is None:
            return None
        try:
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
            except OSError:
                self._proc.terminate()
            try:
                self._proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                except OSError:
                    self._proc.kill()
                self._proc.wait(timeout=5.0)
        if self._stdout_thread is not None:
            self._stdout_thread.join(timeout=2.0)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2.0)
        return self._proc.returncode

    def __enter__(self) -> EngineClient:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
