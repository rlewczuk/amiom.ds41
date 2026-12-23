# SPDX-License-Identifier: Apache-2.0
"""Stdlib HTTP/1.1 + OpenSSL TLS + SSE client and managed subprocess wrapper for build/amiom-server."""

from __future__ import annotations

import http.client
import json
import os
import signal
import ssl
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from amiom_eval.client import EngineOptions, build_engine_argv, find_binary


class ServerError(RuntimeError):
    """Raised on server startup failure or invalid HTTP/TLS responses."""


class ServerClient:
    """Zero-dependency HTTP/1.1 + TLS + SSE client for `build/amiom-server`."""

    def __init__(
        self,
        base_url: str,
        *,
        ca_cert: Path | str | None = None,
        insecure: bool = False,
        api_key: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid server URL: {base_url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._ssl_ctx: ssl.SSLContext | None = None
        if self.scheme == "https":
            if insecure:
                self._ssl_ctx = ssl._create_unverified_context()
            elif ca_cert:
                self._ssl_ctx = ssl.create_default_context(cafile=str(ca_cert))
            else:
                self._ssl_ctx = ssl.create_default_context()

    def _connect(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout_s, context=self._ssl_ctx)
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)

    def _headers(self, extra: dict[str, str] | None, *, has_body: bool) -> dict[str, str]:
        hdrs: dict[str, str] = {"Accept": "application/json"}
        if has_body:
            hdrs["Content-Type"] = "application/json"
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def request_json(
        self,
        method: str,
        path: str,
        body: Any | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], Any]:
        conn = self._connect()
        try:
            raw_body = json.dumps(body).encode("utf-8") if body is not None else None
            conn.request(method, path, body=raw_body, headers=self._headers(headers, has_body=raw_body is not None))
            resp = conn.getresponse()
            data = resp.read().decode("utf-8", errors="replace")
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            try:
                parsed: Any = json.loads(data) if data.strip() else {}
            except json.JSONDecodeError:
                parsed = data
            return resp.status, resp_headers, parsed
        finally:
            conn.close()

    def stream_sse(
        self,
        method: str,
        path: str,
        body: Any | None = None,
        headers: dict[str, str] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[int, dict[str, str], list[dict[str, Any]]]:
        conn = self._connect()
        try:
            raw_body = json.dumps(body).encode("utf-8") if body is not None else None
            hdrs = self._headers(headers, has_body=raw_body is not None)
            hdrs["Accept"] = "text/event-stream"
            conn.request(method, path, body=raw_body, headers=hdrs)
            resp = conn.getresponse()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            if resp.status != 200:
                text = resp.read().decode("utf-8", errors="replace")
                return resp.status, resp_headers, [{"error": text}]
            events: list[dict[str, Any]] = []
            current_event: str | None = None
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    current_event = None
                    continue
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                    continue
                if line.startswith("data:"):
                    payload_str = line[5:].strip()
                    if payload_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload_str)
                    except json.JSONDecodeError:
                        obj = {"raw": payload_str}
                    if current_event is not None and isinstance(obj, dict) and "_sse_event" not in obj:
                        obj["_sse_event"] = current_event
                    if on_event is not None and isinstance(obj, dict):
                        on_event(obj)
                    events.append(obj)
            return resp.status, resp_headers, events
        finally:
            conn.close()

    def health(self) -> tuple[int, dict[str, str], Any]:
        return self.request_json("GET", "/health")

    def models(self) -> tuple[int, dict[str, str], Any]:
        return self.request_json("GET", "/v1/models")

    def chat_completions(
        self,
        payload: dict[str, Any],
        *,
        stream: bool = False,
        headers: dict[str, str] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[int, dict[str, str], Any]:
        req = dict(payload)
        req["stream"] = stream
        if stream:
            return self.stream_sse("POST", "/v1/chat/completions", req, headers=headers, on_event=on_event)
        return self.request_json("POST", "/v1/chat/completions", req, headers=headers)

    def responses(
        self,
        payload: dict[str, Any],
        *,
        stream: bool = False,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], Any]:
        req = dict(payload)
        req["stream"] = stream
        if stream:
            return self.stream_sse("POST", "/v1/responses", req, headers=headers)
        return self.request_json("POST", "/v1/responses", req, headers=headers)

    def cache_list(self) -> tuple[int, dict[str, str], Any]:
        return self.request_json("GET", "/v1/ttiom/cache")

    def cache_get(self, entry: str) -> tuple[int, dict[str, str], Any]:
        return self.request_json("GET", f"/v1/ttiom/cache/{entry}")

    def cache_put(self, entry: str, payload: dict[str, Any]) -> tuple[int, dict[str, str], Any]:
        return self.request_json("PUT", f"/v1/ttiom/cache/{entry}", payload)

    def cache_delete(self, entry: str) -> tuple[int, dict[str, str], Any]:
        return self.request_json("DELETE", f"/v1/ttiom/cache/{entry}")


def extract_tool_calls(chat_response: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract OpenAI/DSML tool calls from a non-streaming Chat Completions response."""
    calls: list[dict[str, Any]] = []
    for choice in chat_response.get("choices") or []:
        msg = choice.get("message") or {}
        for tc in msg.get("tool_calls") or []:
            calls.append(tc)
    return calls


class ManagedServer:
    """Context manager that launches `build/amiom-server` on an ephemeral localhost port."""

    def __init__(
        self,
        *,
        server_bin: Path | str | None = None,
        engine_bin: Path | str | None = None,
        engine_opts: EngineOptions | None = None,
        fake_backend: bool = False,
        engine_sets: Sequence[str] = (),
        server_sets: Sequence[str] = (),
        tls_cert: Path | str | None = None,
        tls_key: Path | str | None = None,
        startup_timeout_s: float = 600.0,
    ) -> None:
        self.server_bin = Path(server_bin) if server_bin else find_binary("amiom-server")
        self.engine_opts = engine_opts or EngineOptions(
            engine=engine_bin if engine_bin else find_binary("amiom"),
            fake_backend=fake_backend,
        )
        self.engine_sets = list(engine_sets)
        self.server_sets = list(server_sets)
        self.tls_cert = Path(tls_cert) if tls_cert else None
        self.tls_key = Path(tls_key) if tls_key else None
        self.startup_timeout_s = startup_timeout_s

        self._proc: subprocess.Popen[str] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._listening_ev = threading.Event()
        self.logs: list[str] = []
        self.stderr_logs: list[str] = []
        self.base_url: str = ""

    def start(self) -> ManagedServer:
        engine_cmd = build_engine_argv(self.engine_opts)
        argv = [str(self.server_bin)]
        if self.tls_cert and self.tls_key:
            argv.extend(
                [
                    "--set",
                    "listen.http=",
                    "--set",
                    "listen.https=127.0.0.1:0",
                    "--set",
                    f"tls.cert={self.tls_cert}",
                    "--set",
                    f"tls.key={self.tls_key}",
                ]
            )
        else:
            argv.extend(["--set", "listen.http=127.0.0.1:0"])

        argv.extend(["--set", f"engine.command={json.dumps(engine_cmd)}"])
        if self.engine_sets:
            argv.extend(["--set", f"engine.set={json.dumps(self.engine_sets)}"])
        for kv in self.server_sets:
            argv.extend(["--set", kv])

        self._proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            start_new_session=True,
        )
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

        deadline = time.monotonic() + self.startup_timeout_s
        while not self._listening_ev.is_set():
            if self._proc.poll() is not None:
                self.close()
                raise ServerError(
                    f"amiom-server exited ({self._proc.returncode}) before listening; "
                    f"logs={self.logs[-5:]} stderr={self.stderr_logs[-5:]}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise ServerError("Timed out waiting for amiom-server listening event")
            self._listening_ev.wait(timeout=min(0.1, remaining))

        # Wait until /health reports ready/ok
        cli = ServerClient(self.base_url, insecure=bool(self.tls_cert), timeout_s=5.0)
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                self.close()
                raise ServerError(f"amiom-server exited ({self._proc.returncode}) before healthy")
            try:
                status, _, body = cli.health()
                if status == 200 and isinstance(body, dict) and body.get("status") in ("ok", "ready"):
                    return self
            except OSError:
                pass
            time.sleep(0.1)

        self.close()
        raise ServerError(f"Timed out waiting for {self.base_url}/health to become ready")

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            s = line.rstrip("\r\n")
            if not s:
                continue
            self.logs.append(s)
            try:
                msg = json.loads(s)
            except json.JSONDecodeError:
                continue
            if msg.get("event") == "listening" or msg.get("type") == "listening":
                addr = msg.get("https") or msg.get("http") or msg.get("address") or ""
                if addr:
                    scheme = "https" if (self.tls_cert or msg.get("https")) else "http"
                    self.base_url = f"{scheme}://{addr}"
                    self._listening_ev.set()

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for line in self._proc.stderr:
            s = line.rstrip("\r\n")
            if s:
                self.stderr_logs.append(s)

    def close(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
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

    def __enter__(self) -> ManagedServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
