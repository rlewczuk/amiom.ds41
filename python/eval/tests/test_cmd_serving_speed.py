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


def test_multi_session_queueing_over_cap(tmp_path: Path):
    out_q = tmp_path / "ms_queue"
    rc = main(
        [
            "multi-session",
            "--fake-backend",
            "--sessions",
            "2",
            "--requests",
            "5",
            "--prompt-len",
            "16",
            "--decode-tokens",
            "4",
            "--via",
            "engine",
            "--out",
            str(out_q),
        ]
    )
    summary = json.loads((out_q / "summary.json").read_text())
    assert rc == 0, json.dumps(summary, indent=2)
    assert summary["passed"] is True
    assert summary["metrics"]["requests"] == 5
    assert summary["metrics"]["telemetry"]["vram_allocated_bytes_delta"] == 0


def test_cache_restore_even_odd_and_coalescing(tmp_path: Path):
    out_cr = tmp_path / "cr_ext"
    rc = main(
        [
            "cache-restore",
            "--fake-backend",
            "--prefix-tokens",
            "1024",
            "--decode-tokens",
            "6",
            "--set",
            "prompt_cache.min_tokens=512",
            "--set",
            "fake.kv_logits=true",
            "--check-ssd-restart",
            "--check-even-odd",
            "--check-coalescing",
            "--check-smart-points",
            "--via",
            "engine",
            "--out",
            str(out_cr),
        ]
    )
    summary = json.loads((out_cr / "summary.json").read_text())
    assert rc == 0, json.dumps(summary, indent=2)
    assert summary["passed"] is True
    assert summary["gates"]["checks"]["even_odd_parity"] is True
    assert summary["gates"]["checks"]["coalescing_4way"] is True
    assert summary["gates"]["checks"]["smart_points"] is True
    assert summary["metrics"]["even_odd"]["even"]["ssd"]["passed"] is True
    assert summary["metrics"]["even_odd"]["odd"]["ssd"]["passed"] is True
    assert summary["metrics"]["peak_staging_bytes"] is not None
    assert summary["metrics"]["peak_staging_bytes"] <= 8 * 1024 * 1024


def test_cache_restore_pass1_staging_overrun_fails_even_when_pass2_zero(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from amiom_eval.commands import cache_restore as cr_mod

    call_idx = {"n": 0}

    class FakeClient:
        def __init__(self, opts):
            self._idx = call_idx["n"]
            call_idx["n"] += 1
            self.memory_ledger = None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def generate(self, req_id, tokens, max_tokens=1, temperature=0.0, cache=None):
            cached = 32 if req_id in ("warm_host", "warm_ssd") else 0
            return {
                "tokens": [{"token": 10}, {"token": 11}],
                "final": {"finish_reason": "length", "cached_tokens": cached},
            }

        def cache_stats(self, req_id="cstats"):
            if self._idx == 0:
                # Pass 1 reports > 8 MiB staging peak
                return {
                    "final": {
                        "result": {
                            "counters": {"evictions": 2},
                            "tiers": {"ssd": {"used_bytes": 1024, "peak_staging_bytes": 9 * 1024 * 1024}},
                        }
                    }
                }
            # Pass 2 (fresh restart) reports 0 B staging peak
            return {
                "final": {
                    "result": {
                        "counters": {"evictions": 0},
                        "tiers": {"ssd": {"used_bytes": 1024, "peak_staging_bytes": 0}},
                    }
                }
            }

    monkeypatch.setattr(cr_mod, "EngineClient", FakeClient)
    monkeypatch.setattr(cr_mod, "engine_options_from_args", lambda *a, **kw: SimpleNamespace())

    args = SimpleNamespace(
        via="engine",
        fake_backend=True,
        prefix_tokens=32,
        decode_tokens=2,
        cache_dir=str(tmp_path / "ssd"),
        check_ssd_restart=True,
        check_spill=True,
        check_even_odd=False,
        check_coalescing=False,
        check_smart_points=False,
    )
    res = cr_mod.run_cache_restore(args, tmp_path / "out")
    assert res["passed"] is False
    assert res["metrics"]["peak_staging_bytes"] == 9 * 1024 * 1024
    assert res["gates"]["checks"]["peak_staging_within_8mib"] is False
    assert res["gates"]["checks"]["spill_evictions_positive"] is True
    assert res["gates"]["checks"]["spill_ssd_used_positive"] is True


def test_multi_session_profiles_default_flags_and_caller_overrides(tmp_path: Path, monkeypatch):
    from amiom_eval.cli import build_parser
    from amiom_eval.commands import multi_session as ms_mod

    captured: list = []

    class FakeEngineClient:
        def __init__(self, opts):
            captured.append(opts)
            self.memory_ledger = {"cap_source": "mem_available"}
            self.host_cache_loaded_event = {
                "collapse_chunks_failed": 0,
                "thp_mapped_bytes": 1024 * 1024,
                "anon_huge_bytes": 1024 * 1024,
            }
            self.ready_event = {"vram_allocated_bytes": 4096}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def generate(self, req_id, tokens, max_tokens=1, temperature=0.0):
            return {
                "tokens": [{"token": 1, "ms": 1.0}],
                "final": {
                    "finish_reason": "length",
                    "completion_tokens": 1,
                    "timings": {"decode_tok_s": 10.0},
                    "stats": {
                        "ssd_expert_bytes": 0,
                        "offline_picks": 0,
                        "engram_nvme_bytes": 0,
                        "stall_ms": 0.0,
                        "vram_allocated_bytes": 4096,
                    },
                },
            }

        def sample_proc(self):
            return 1024, {}

    class FakeManagedServer:
        def __init__(self, server_bin, engine_opts):
            captured.append(engine_opts)
            self.base_url = "http://127.0.0.1:0"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class FakeServerClient:
        def __init__(self, base_url, timeout_s=60.0):
            self.base_url = base_url

        def models(self):
            return 200, {}, {"data": [{"id": "deepseek-v4.1-flash"}]}

        def chat_completions(self, payload, stream=True, on_event=None):
            if on_event:
                on_event({"choices": [{"delta": {"content": "ok"}}]})
            return 200, {}, [{"usage": {"completion_tokens": 1}}]

    monkeypatch.setattr(ms_mod, "EngineClient", FakeEngineClient)
    monkeypatch.setattr(ms_mod, "ManagedServer", FakeManagedServer)
    monkeypatch.setattr(ms_mod, "ServerClient", FakeServerClient)
    monkeypatch.setattr(ms_mod, "find_binary", lambda name, override=None: Path(f"/fake/{name}"))

    parser = build_parser()
    for profile, (exp_s, exp_ctx) in ms_mod.PROFILES.items():
        for via in ("engine", "server"):
            captured.clear()
            args = parser.parse_args(
                [
                    "multi-session",
                    "--fake-backend",
                    "--via",
                    via,
                    "--profile",
                    profile,
                    "--prompt-len",
                    "16",
                    "--decode-tokens",
                    "2",
                ]
            )
            res = ms_mod.run_multi_session(args, tmp_path / f"{profile}_{via}")
            assert res["passed"] is True
            assert len(captured) == 1
            opts = captured[0]
            assert opts.drafter is None
            assert not any(s.startswith("memory.cap_mib=") for s in opts.sets)
            assert f"sessions={exp_s}" in opts.sets
            assert f"context_length={exp_ctx}" in opts.sets

    # Explicit caller overrides (--drafter, --set memory.cap_mib=...) are preserved verbatim.
    for via in ("engine", "server"):
        captured.clear()
        args = parser.parse_args(
            [
                "multi-session",
                "--fake-backend",
                "--via",
                via,
                "--profile",
                "4x1m",
                "--prompt-len",
                "16",
                "--decode-tokens",
                "2",
                "--drafter",
                "embedded",
                "--set",
                "memory.cap_mib=218000",
            ]
        )
        res = ms_mod.run_multi_session(args, tmp_path / f"override_{via}")
        assert res["passed"] is True
        assert len(captured) == 1
        opts = captured[0]
        assert opts.drafter == "embedded"
        assert "memory.cap_mib=218000" in opts.sets
