# SPDX-License-Identifier: Apache-2.0
"""End-to-end --fake-backend CLI tests for multi-session, cache-restore, server-smoke, speed, batch-speed."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from amiom_eval.cli import main


def test_multi_session_engine_and_server_smoke(tmp_path: Path):
    out_eng = tmp_path / "ms_engine"
    rc = main(
        [
            "multi-session",
            "--fake-backend",
            "--sessions",
            "2",
            "--prompt-len",
            "16",
            "--decode-tokens",
            "6",
            "--via",
            "engine",
            "--out",
            str(out_eng),
        ]
    )
    summary = json.loads((out_eng / "summary.json").read_text())
    assert rc == 0, json.dumps(summary, indent=2)
    assert summary["passed"] is True
    assert summary["metrics"]["sessions"] == 2
    assert summary["metrics"]["telemetry"]["ssd_expert_bytes"] == 0
    assert (out_eng / "report.md").is_file()

    # Via amiom-server
    out_srv = tmp_path / "ms_server"
    rc_srv = main(
        [
            "multi-session",
            "--fake-backend",
            "--sessions",
            "2",
            "--prompt-len",
            "16",
            "--decode-tokens",
            "4",
            "--via",
            "server",
            "--out",
            str(out_srv),
        ]
    )
    assert rc_srv == 0
    summary_srv = json.loads((out_srv / "summary.json").read_text())
    assert summary_srv["passed"] is True
    for key in ("per_session_tok_s_mean", "ttft_ms_p50", "ttft_ms_p95", "gap_ms_p50", "gap_ms_p95"):
        assert key in summary_srv["metrics"], f"missing {key} in server multi-session metrics"


def test_multi_session_fails_on_stall_breach(tmp_path: Path):
    out_fail = tmp_path / "ms_stall_fail"
    # --max-stall-ms -1 forces stall gate breach (0.0 > -1.0) -> exit 1
    rc = main(
        [
            "multi-session",
            "--fake-backend",
            "--sessions",
            "1",
            "--prompt-len",
            "8",
            "--decode-tokens",
            "4",
            "--max-stall-ms",
            "-1.0",
            "--out",
            str(out_fail),
        ]
    )
    assert rc == 1
    summary = json.loads((out_fail / "summary.json").read_text())
    assert summary["passed"] is False


def test_cache_restore_engine_and_server_smoke(tmp_path: Path):
    out_eng = tmp_path / "cr_engine"
    rc = main(
        [
            "cache-restore",
            "--fake-backend",
            "--prefix-tokens",
            "32",
            "--decode-tokens",
            "6",
            "--set",
            "prompt_cache.min_tokens=16",
            "--check-ssd-restart",
            "--via",
            "engine",
            "--out",
            str(out_eng),
        ]
    )
    summary = json.loads((out_eng / "summary.json").read_text())
    assert rc == 0, json.dumps(summary, indent=2)
    assert summary["passed"] is True
    assert summary["metrics"]["parity_match"] is True
    assert summary["metrics"]["host_cached_tokens"] > 0
    assert summary["metrics"]["ssd_restore_ms"] is not None
    assert summary["gates"]["checks"]["ssd_restore_parity"] is True
    assert "host_restore_ms" in summary["metrics"]
    assert (out_eng / "report.md").is_file()

    out_srv = tmp_path / "cr_server"
    rc_srv = main(
        [
            "cache-restore",
            "--fake-backend",
            "--prefix-tokens",
            "32",
            "--decode-tokens",
            "4",
            "--set",
            "prompt_cache.min_tokens=16",
            "--via",
            "server",
            "--out",
            str(out_srv),
        ]
    )
    summary_srv = json.loads((out_srv / "summary.json").read_text())
    assert rc_srv == 0, json.dumps(summary_srv, indent=2)
    assert summary_srv["passed"] is True


def test_server_smoke_http_and_tls(tmp_path: Path):
    out_http = tmp_path / "ss_http"
    rc = main(
        [
            "server-smoke",
            "--fake-backend",
            "--max-tokens",
            "6",
            "--out",
            str(out_http),
        ]
    )
    summary = json.loads((out_http / "summary.json").read_text())
    assert rc == 0, json.dumps(summary, indent=2)
    assert summary["passed"] is True
    checks = summary["gates"]["checks"]
    for key in ("health", "models", "chat_nonstream", "chat_stream", "chat_tools", "chat_json_constraint", "responses", "cache_api"):
        assert checks[key] is True, f"check {key} failed: {summary}"

    if shutil.which("openssl"):
        out_tls = tmp_path / "ss_tls"
        rc_tls = main(
            [
                "server-smoke",
                "--fake-backend",
                "--tls",
                "--insecure",
                "--max-tokens",
                "4",
                "--out",
                str(out_tls),
            ]
        )
        summary_tls = json.loads((out_tls / "summary.json").read_text())
        assert rc_tls == 0, json.dumps(summary_tls, indent=2)
        assert summary_tls["passed"] is True


def test_speed_and_batch_speed_smoke(tmp_path: Path):
    out_sp = tmp_path / "speed_out"
    rc_sp = main(
        [
            "speed",
            "--fake-backend",
            "--prompt-lens",
            "16,32",
            "--decode-tokens",
            "6",
            "--warmup",
            "1",
            "--reps",
            "2",
            "--out",
            str(out_sp),
        ]
    )
    summary_sp = json.loads((out_sp / "summary.json").read_text())
    assert rc_sp == 0, json.dumps(summary_sp, indent=2)
    assert summary_sp["passed"] is True
    assert len(summary_sp["metrics"]["points"]) == 2
    assert (out_sp / "report.md").is_file()

    out_bs = tmp_path / "batch_speed_out"
    rc_bs = main(
        [
            "batch-speed",
            "--fake-backend",
            "--concurrencies",
            "1,2",
            "--prompt-len",
            "16",
            "--decode-tokens",
            "6",
            "--out",
            str(out_bs),
        ]
    )
    summary_bs = json.loads((out_bs / "summary.json").read_text())
    assert rc_bs == 0, json.dumps(summary_bs, indent=2)
    assert summary_bs["passed"] is True
    assert len(summary_bs["metrics"]["points"]) == 2
    assert (out_bs / "report.md").is_file()
