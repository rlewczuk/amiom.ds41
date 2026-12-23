# SPDX-License-Identifier: Apache-2.0
"""Offline unit and --fake-backend integration tests for client.py and http_client.py."""

from __future__ import annotations

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from amiom_eval.client import EngineClient, EngineOptions, build_engine_argv, find_binary
from amiom_eval.http_client import ManagedServer, ServerClient


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def test_build_engine_argv_wraps_non_fake_in_device_run():
    opts = EngineOptions(
        engine=Path("build/amiom"),
        device_run=Path("scripts/device-run"),
        model="/v/data1/model.gguf",
        engram_file="/v/data1/engram.gguf",
        drafter="embedded",
        prefill_keep_tokens=2560,
        sets=["sessions=4", "context_length=1048576"],
        timeout_s=900,
        fake_backend=False,
    )
    argv = build_engine_argv(opts)
    assert argv[:7] == ["scripts/device-run", "--all-gpus", "--ram", "--timeout", "900", "--", "build/amiom"]
    assert "--model" in argv and "/v/data1/model.gguf" in argv
    assert "--engram-file" in argv and "/v/data1/engram.gguf" in argv
    assert "--drafter" in argv and "embedded" in argv
    assert "--prefill-keep-tokens" in argv and "2560" in argv
    assert "--set" in argv and "sessions=4" in argv

    # Override --gpus 2 and --no-ram-lock
    opts_2 = EngineOptions(
        engine=Path("build/amiom"),
        device_run=Path("scripts/device-run"),
        gpus=2,
        ram_lock=False,
        timeout_s=300,
        fake_backend=False,
    )
    argv_2 = build_engine_argv(opts_2)
    assert argv_2[:6] == ["scripts/device-run", "--gpus", "2", "--timeout", "300", "--"]
    assert "--ram" not in argv_2

    # Fake backend runs build/amiom directly without device-run
    opts_fake = EngineOptions(engine=Path("build/amiom"), fake_backend=True, sets=["sessions=2"])
    argv_fake = build_engine_argv(opts_fake)
    assert argv_fake[0] == "build/amiom"
    assert "--fake-backend" in argv_fake
    assert "device-run" not in " ".join(argv_fake)


def test_engine_client_fake_backend_protocol6_multiplex_score_and_cache():
    engine_bin = find_binary("amiom", start=_repo_root())
    assert engine_bin.exists(), f"missing {engine_bin}"

    opts = EngineOptions(
        engine=engine_bin,
        fake_backend=True,
        sets=["sessions=2", "prompt_cache.host.mib=64"],
    )
    with EngineClient(opts) as client:
        assert client.ready_event is not None
        assert client.ready_event["protocol"] == 6
        assert client.cache_loaded_event is not None
        assert client.host_cache_loaded_event is not None

        # Count
        cnt = client.count(req_id="c1", text="Hello world")
        assert cnt["final"]["finish_reason"] == "done"
        assert cnt["final"]["prompt_tokens"] > 0

        # Concurrent generate multiplexing
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(client.generate, req_id="g1", text="Alpha", max_tokens=4, temperature=0.0)
            f2 = pool.submit(client.generate, req_id="g2", text="Beta", max_tokens=4, temperature=0.0)
            r1 = f1.result()
            r2 = f2.result()
        assert r1["final"]["id"] == "g1"
        assert r2["final"]["id"] == "g2"
        assert len(r1["tokens"]) > 0
        assert len(r2["tokens"]) > 0
        assert "dspark" in r1["final"]["stats"]
        assert "ssd_expert_bytes" in r1["final"]["stats"]
        assert "engram_nvme_bytes" in r1["final"]["stats"]

        # Score with Protocol 6 start field
        sc = client.score(req_id="s1", tokens=[0, 65, 66, 67, 68, 69], start=2)
        assert sc["final"]["finish_reason"] == "done"
        assert [row.pos for row in sc["rows"]] == [2, 3, 4]

        # Cache stats
        cs = client.cache_stats(req_id="k1")
        assert cs["final"]["finish_reason"] == "done"


def test_server_client_http_and_tls_against_amiom_server(tmp_path: Path):
    engine_bin = find_binary("amiom", start=_repo_root())
    server_bin = find_binary("amiom-server", start=_repo_root())
    assert engine_bin.exists() and server_bin.exists()

    # Plain HTTP smoke
    with ManagedServer(
        server_bin=server_bin,
        engine_bin=engine_bin,
        fake_backend=True,
        engine_sets=["prompt_cache.host.mib=64"],
    ) as srv:
        cli = ServerClient(srv.base_url)
        st, _, health = cli.health()
        assert st == 200
        assert health["status"] in ("ok", "ready")

        st_m, _, models = cli.models()
        assert st_m == 200
        assert len(models["data"]) >= 1

        # Non-streaming chat completion
        st_c, _, chat = cli.chat_completions(
            {"model": models["data"][0]["id"], "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4},
            stream=False,
        )
        assert st_c == 200
        assert "choices" in chat

        # Streaming SSE chat completion
        st_s, _, chunks = cli.chat_completions(
            {"model": models["data"][0]["id"], "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4},
            stream=True,
        )
        assert st_s == 200
        assert len(chunks) >= 1

        # Prompt cache list
        st_k, _, cache_body = cli.cache_list()
        assert st_k == 200
        assert isinstance(cache_body, dict)

    # TLS smoke with self-signed cert (if openssl is available)
    if shutil.which("openssl"):
        cert = tmp_path / "cert.pem"
        key = tmp_path / "key.pem"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                str(key),
                "-out",
                str(cert),
                "-days",
                "1",
                "-subj",
                "/CN=127.0.0.1",
            ],
            check=True,
            capture_output=True,
        )
        with ManagedServer(
            server_bin=server_bin,
            engine_bin=engine_bin,
            fake_backend=True,
            tls_cert=cert,
            tls_key=key,
        ) as tls_srv:
            assert tls_srv.base_url.startswith("https://")
            tls_cli = ServerClient(tls_srv.base_url, insecure=True)
            st_t, _, health_t = tls_cli.health()
            assert st_t == 200
            assert health_t["status"] in ("ok", "ready")
