# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for report.py and cli.py (all 9 subcommands, exit code 2, artifact writing)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from amiom_eval.cli import SUBCOMMANDS, build_parser, engine_options_from_args, main
from amiom_eval.report import resolve_out_dir, write_artifacts


def test_cli_exposes_all_nine_subcommands_and_exits_2_on_invalid():
    expected = {
        "quality",
        "llama-parity",
        "ced",
        "dspark",
        "multi-session",
        "cache-restore",
        "server-smoke",
        "speed",
        "batch-speed",
    }
    assert set(SUBCOMMANDS) == expected

    parser = build_parser()
    help_text = parser.format_help()
    for cmd in expected:
        assert cmd in help_text

    # Invalid subcommand -> exit 2
    with pytest.raises(SystemExit) as exc:
        main(["no-such-command"])
    assert exc.value.code == 2

    # Invalid flag -> exit 2
    with pytest.raises(SystemExit) as exc2:
        main(["quality", "--definitely-unknown-flag"])
    assert exc2.value.code == 2


def test_amiom_eval_console_entrypoint_help():
    proc = subprocess.run(
        [sys.executable, "-m", "amiom_eval.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for cmd in SUBCOMMANDS:
        assert cmd in proc.stdout


def test_report_write_artifacts_and_resolve_out_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AMIOM_DATA_DIR", str(tmp_path / "data"))
    auto_dir = resolve_out_dir(None, "quality")
    assert auto_dir.exists()
    assert str(tmp_path / "data" / "eval") in str(auto_dir)

    explicit = resolve_out_dir(tmp_path / "custom", "speed")
    assert explicit == tmp_path / "custom"
    assert explicit.exists()

    summary = {
        "command": "quality",
        "passed": True,
        "manifest": {"model": Path("/tmp/model.gguf"), "fake_backend": True},
        "machine": {
            "start": {"time": "2026-12-23T00:00:00+00:00", "load1": 1.2, "io_full_avg60": 0.1},
            "end": {"time": "2026-12-23T00:00:10+00:00", "load1": 1.3, "io_full_avg60": 0.2},
        },
        "metrics": {"kl": 0.001, "nan_example": float("nan")},
        "gates": {"passed": True, "checks": {"kl_ok": True}, "failures": []},
    }
    summary_path, report_path = write_artifacts(explicit, summary)
    assert summary_path.is_file()
    assert report_path.is_file()

    parsed = json.loads(summary_path.read_text(encoding="utf-8"))
    assert parsed["passed"] is True
    assert parsed["manifest"]["model"] == "/tmp/model.gguf"
    assert parsed["metrics"]["nan_example"] is None
    assert "machine" in parsed and "start" in parsed["machine"] and "end" in parsed["machine"]

    md = report_path.read_text(encoding="utf-8")
    assert "quality" in md
    assert "PASS" in md


def test_engine_options_from_args_preserves_caller_sets_over_defaults():
    parser = build_parser()
    args = parser.parse_args(
        [
            "cache-restore",
            "--set",
            "prompt_cache.host.mib=2048",
            "--set",
            "kv.format=compact_fp4_fp8",
        ]
    )
    opts = engine_options_from_args(
        args,
        default_sets=["prompt_cache.host.mib=64", "prompt_cache.min_tokens=16"],
        extra_sets=["kv.format=bf16_debug"],
    )
    # Caller's prompt_cache.host.mib=2048 is preserved (default 64 is not appended after it)
    assert "prompt_cache.host.mib=2048" in opts.sets
    assert "prompt_cache.host.mib=64" not in opts.sets
    # Missing default key is applied
    assert "prompt_cache.min_tokens=16" in opts.sets
    # Forced arm override in extra_sets still comes after caller sets
    assert opts.sets[-1] == "kv.format=bf16_debug"


def test_dspark_cli_top_k_default_and_override():
    parser = build_parser()
    assert parser.parse_args(["dspark"]).top_k == 40
    assert parser.parse_args(["dspark", "--top-k", "16"]).top_k == 16
