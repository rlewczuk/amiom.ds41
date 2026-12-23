# SPDX-License-Identifier: Apache-2.0
"""End-to-end --fake-backend CLI tests for quality, llama-parity, ced, and dspark."""

from __future__ import annotations

import json
from pathlib import Path

from amiom_eval.cli import main
from amiom_eval.client import EngineClient, EngineOptions, find_binary
from amiom_eval.rows import Row, write_rows


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _make_fake_teacher(
    tmp_path: Path,
    tokens: list[int],
    *,
    tamper_argmax: bool = False,
    sharpen_margin: bool = False,
) -> tuple[Path, Path]:
    """Capture a real --fake-backend Teacher TSV so identical runs get KL=0 and top1=1."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    ids_path = tmp_path / "set.ids.json"
    ids_path.write_text(json.dumps({"seg0": tokens}), encoding="utf-8")

    engine_bin = find_binary("amiom", start=_repo_root())
    with EngineClient(EngineOptions(engine=engine_bin, fake_backend=True)) as client:
        sc = client.score(req_id="ref", tokens=tokens)
        rows = sc["rows"]

    if tamper_argmax or sharpen_margin:
        adjusted: list[Row] = []
        for r in rows:
            if tamper_argmax:
                alt_top = tuple(
                    ((tid + 1) % 256, -0.01 if idx == 0 else -5.0 - idx * 0.1)
                    for idx, (tid, _) in enumerate(r.top64)
                )
            else:
                alt_top = tuple(
                    (tid, -0.01 if idx == 0 else -5.0 - idx * 0.1)
                    for idx, (tid, _) in enumerate(r.top64)
                )
            adjusted.append(
                Row(
                    pos=r.pos,
                    target=r.target,
                    logp_target=-0.01,
                    argmax=alt_top[0][0],
                    logp_argmax=alt_top[0][1],
                    logp_eos=r.logp_eos,
                    top64=alt_top,
                )
            )
        rows = adjusted

    tsv_path = tmp_path / "teacher.tsv"
    write_rows(tsv_path, {"seg0": rows})
    return ids_path, tsv_path


def test_quality_cmd_pass_and_threshold_breach(tmp_path: Path):
    tokens = [0, 65, 66, 67, 68, 69, 70, 71, 72]
    ids_path, tsv_path = _make_fake_teacher(tmp_path / "pass", tokens)
    out_pass = tmp_path / "out_pass"

    rc = main(
        [
            "quality",
            "--fake-backend",
            "--ids",
            str(ids_path),
            "--teacher",
            str(tsv_path),
            "--last",
            "4",
            "--prefix-prefill",
            "--set",
            "prompt_cache.host.mib=64",
            "--max-kl",
            "0.01",
            "--out",
            str(out_pass),
        ]
    )
    summary = json.loads((out_pass / "summary.json").read_text())
    assert rc == 0, json.dumps(summary, indent=2)
    assert summary["passed"] is True
    assert (out_pass / "report.md").is_file()
    assert (out_pass / "run.tsv").is_file()
    assert summary["metrics"]["compare"]["all"]["positions"] == 4
    assert summary["metrics"]["compare"]["all"]["kl"] < 1e-4

    # Confident teacher with matching argmax passes --min-conf-top1 0.99
    ids_conf, tsv_conf = _make_fake_teacher(tmp_path / "conf", tokens, sharpen_margin=True)
    out_conf = tmp_path / "out_conf"
    rc_conf = main(
        [
            "quality",
            "--fake-backend",
            "--ids",
            str(ids_conf),
            "--teacher",
            str(tsv_conf),
            "--min-conf-top1",
            "0.99",
            "--out",
            str(out_conf),
        ]
    )
    assert rc_conf == 0
    assert json.loads((out_conf / "summary.json").read_text())["metrics"]["compare"]["all"]["top1_confident"] == 1.0

    # Intentionally failing threshold against tampered teacher -> exit 1
    ids_bad, tsv_bad = _make_fake_teacher(tmp_path / "fail", tokens, tamper_argmax=True)
    out_fail = tmp_path / "out_fail"
    rc_fail = main(
        [
            "quality",
            "--fake-backend",
            "--ids",
            str(ids_bad),
            "--teacher",
            str(tsv_bad),
            "--max-kl",
            "0.001",
            "--min-conf-top1",
            "0.99",
            "--out",
            str(out_fail),
        ]
    )
    assert rc_fail == 1
    summary_fail = json.loads((out_fail / "summary.json").read_text())
    assert summary_fail["passed"] is False
    assert len(summary_fail["gates"]["failures"]) >= 1


def test_llama_parity_cmd_pass_and_bf16_breach(tmp_path: Path):
    tokens = [0, 65, 66, 67, 68, 69]
    ids_path, ref_tsv = _make_fake_teacher(tmp_path / "ok", tokens)
    out_ok = tmp_path / "out_ok"

    rc = main(
        [
            "llama-parity",
            "--fake-backend",
            "--ids",
            str(ids_path),
            "--ref-tsv",
            str(ref_tsv),
            "--bf16-kv-check",
            "--teacher-ids",
            str(ids_path),
            "--teacher-tsv",
            str(ref_tsv),
            "--max-kl",
            "0.01",
            "--max-bf16-kl",
            "0.01",
            "--out",
            str(out_ok),
        ]
    )
    assert rc == 0
    summary = json.loads((out_ok / "summary.json").read_text())
    assert summary["passed"] is True
    assert "compact_kv" in summary["metrics"]
    assert "bf16_kv" in summary["metrics"]
    assert "teacher_1214" in summary["metrics"]

    # Breach --max-bf16-kl against tampered reference
    ids_bad, ref_bad = _make_fake_teacher(tmp_path / "bad", tokens, tamper_argmax=True)
    out_bad = tmp_path / "out_bad"
    rc_bad = main(
        [
            "llama-parity",
            "--fake-backend",
            "--ids",
            str(ids_bad),
            "--ref-tsv",
            str(ref_bad),
            "--bf16-kv-check",
            "--max-bf16-kl",
            "0.001",
            "--out",
            str(out_bad),
        ]
    )
    assert rc_bad == 1


def test_ced_cmd_smoke(tmp_path: Path):
    out_dir = tmp_path / "ced_out"
    rc = main(
        [
            "ced",
            "--fake-backend",
            "--prompt-len",
            "16",
            "--max-exact-kl",
            "0.01",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["passed"] is True
    assert "exact_vs_full" in summary["metrics"]
    assert "opt_in_vs_full" in summary["metrics"]
    assert (out_dir / "report.md").is_file()


def test_dspark_cmd_smoke_and_mismatch_detection(tmp_path: Path):
    out_dir = tmp_path / "dspark_out"
    rc = main(
        [
            "dspark",
            "--fake-backend",
            "--max-tokens",
            "6",
            "--concurrencies",
            "1,2",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["passed"] is True
    assert summary["metrics"]["bit_identical"] is True
    assert "tool_constraint" in summary["metrics"]
    assert "concurrency_sweep" in summary["metrics"]
    assert (out_dir / "report.md").is_file()


def test_dspark_parity_gate_fails_on_non_matching_tokens():
    from amiom_eval.commands.dspark import evaluate_dspark_parity

    ok = evaluate_dspark_parity(greedy_on=[1, 2, 3], greedy_off=[1, 2, 3], stoch_on=[4, 5], stoch_off=[4, 5])
    assert ok["bit_identical"] is True
    assert ok["passed"] is True

    bad = evaluate_dspark_parity(greedy_on=[1, 2, 3], greedy_off=[1, 9, 3], stoch_on=[4, 5], stoch_off=[4, 5])
    assert bad["bit_identical"] is False
    assert bad["passed"] is False

    # Empty token sequences (e.g. from errored generations) must never pass bit_identical
    empty = evaluate_dspark_parity(greedy_on=[], greedy_off=[], stoch_on=[], stoch_off=[])
    assert empty["bit_identical"] is False
    assert empty["passed"] is False
    assert len(empty["failures"]) >= 1


def test_quality_gates_fail_on_empty_positions_and_score_error():
    import pytest

    from amiom_eval.client import EngineError
    from amiom_eval.commands.quality import evaluate_quality_gates, score_segments

    checks, failures = evaluate_quality_gates({"all": {"positions": 0, "kl": 0.0}}, max_kl=0.05)
    assert checks["non_empty_positions"] is False
    assert any("positions=0" in f for f in failures)

    class _ErrorClient:
        def score(self, *, req_id: str, tokens, start: int = 0):
            return {"rows": [], "final": {"id": req_id, "finish_reason": "error", "error": "boom"}}

    with pytest.raises(EngineError, match="finish_reason=error"):
        score_segments(_ErrorClient(), {"seg0": [0, 65, 66]})  # type: ignore[arg-type]


def test_dspark_parity_sweep_split_budget_alignment_and_top_k(tmp_path: Path, monkeypatch):
    import amiom_eval.commands.dspark as dspark_mod
    from amiom_eval.cli import build_parser

    def _run_with_fake_clients(
        argv: list[str],
        *,
        ledger: dict | None,
    ) -> tuple[dict, list[dict]]:
        recorded: list[dict] = []

        class _MockClient:
            def __init__(self, opts):
                self.opts = opts
                self.memory_ledger = ledger
                self.calls: list[dict] = []
                recorded.append({"opts": opts, "calls": self.calls})

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def generate(self, **kwargs):
                self.calls.append(kwargs)
                return {
                    "tokens": [{"token": 10}, {"token": 20}],
                    "final": {
                        "id": kwargs["req_id"],
                        "finish_reason": "length",
                        "completion_tokens": 2,
                        "stats": {"dspark": {"accepted_tokens": 2, "draft_len": 2, "gate_reason": "Enabled"}},
                    },
                }

        monkeypatch.setattr(dspark_mod, "EngineClient", _MockClient)
        monkeypatch.setattr("amiom_eval.cli.find_binary", lambda name, explicit=None: Path("/fake/amiom"))
        args = build_parser().parse_args(["dspark", *argv])
        result = dspark_mod.run_dspark(args, tmp_path)
        return result, recorded

    # 1. Full run: parity ON, parity OFF (with auto cache.budget_mib floored to MiB), sweep ON, sweep OFF.
    res, clients = _run_with_fake_clients(
        ["--concurrencies", "1,2", "--min-p", "0.05", "--top-k", "24"],
        ledger={"vram": {"card_expert_cache": 512 * 1024 * 1024 + 999}},
    )
    assert res["passed"] is True
    assert len(clients) == 4
    p_on, p_off, s_on, s_off = clients

    assert p_on["opts"].drafter == "embedded"
    assert "sessions=1" in p_on["opts"].sets
    assert "deterministic_exec=true" in p_on["opts"].sets
    assert "graph.min_decode_bucket=8" in p_on["opts"].sets
    assert "sampling.min_p=0.05" in p_on["opts"].sets
    assert any(c["req_id"] == "stoch_on" and c["top_k"] == 24 for c in p_on["calls"])

    assert p_off["opts"].drafter == "off"
    assert "sessions=1" in p_off["opts"].sets
    assert "deterministic_exec=true" in p_off["opts"].sets
    assert "graph.min_decode_bucket=8" in p_off["opts"].sets
    assert "cache.budget_mib=512" in p_off["opts"].sets
    assert "sampling.min_p=0.05" in p_off["opts"].sets
    assert any(c["req_id"] == "stoch_off" and c["top_k"] == 24 for c in p_off["calls"])

    for sweep_client, expected_drafter in ((s_on, "embedded"), (s_off, "off")):
        assert sweep_client["opts"].drafter == expected_drafter
        assert "sessions=2" in sweep_client["opts"].sets
        assert "sampling.min_p=0.05" in sweep_client["opts"].sets
        assert not any(kv.startswith("deterministic_exec=") for kv in sweep_client["opts"].sets)
        assert not any(kv.startswith("graph.min_decode_bucket=") for kv in sweep_client["opts"].sets)
        assert not any(kv.startswith("cache.budget_mib=") for kv in sweep_client["opts"].sets)
    assert any(c["req_id"] == "tool_trim" for c in s_on["calls"])

    # 2. Caller-specified --set cache.budget_mib is preserved (not overridden by auto-alignment).
    _, clients_user = _run_with_fake_clients(
        ["--concurrencies", "", "--skip-tool-check", "--set", "cache.budget_mib=256"],
        ledger={"vram": {"card_expert_cache": 512 * 1024 * 1024}},
    )
    assert len(clients_user) == 2
    assert [kv for kv in clients_user[1]["opts"].sets if kv.startswith("cache.budget_mib=")] == ["cache.budget_mib=256"]

    # 3. --fake-backend and missing card_expert_cache skip auto cache.budget_mib.
    _, clients_fake = _run_with_fake_clients(
        ["--fake-backend", "--concurrencies", "", "--skip-tool-check"],
        ledger={"vram": {"card_expert_cache": 512 * 1024 * 1024}},
    )
    assert len(clients_fake) == 2
    assert not any(kv.startswith("cache.budget_mib=") for kv in clients_fake[1]["opts"].sets)

    _, clients_no_ledger = _run_with_fake_clients(
        ["--concurrencies", "", "--skip-tool-check"],
        ledger={"vram": {}},
    )
    assert len(clients_no_ledger) == 2
    assert not any(kv.startswith("cache.budget_mib=") for kv in clients_no_ledger[1]["opts"].sets)

    # 4. Empty --concurrencies without --skip-tool-check skips c_sweep_off but keeps c_sweep_on for tool_trim.
    _, clients_tool_only = _run_with_fake_clients(
        ["--concurrencies", ""],
        ledger={"vram": {}},
    )
    assert len(clients_tool_only) == 3
    assert any(c["req_id"] == "tool_trim" for c in clients_tool_only[2]["calls"])


def test_dspark_sweep_default_context_length_and_override(tmp_path: Path, monkeypatch):
    import amiom_eval.commands.dspark as dspark_mod
    from amiom_eval.cli import build_parser

    def _run(argv: list[str]) -> list[dict]:
        recorded: list[dict] = []

        class _MockClient:
            def __init__(self, opts):
                self.opts = opts
                self.memory_ledger = None
                recorded.append({"opts": opts})

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def generate(self, **kwargs):
                return {
                    "tokens": [{"token": 10}, {"token": 20}],
                    "final": {
                        "id": kwargs["req_id"],
                        "finish_reason": "length",
                        "completion_tokens": 2,
                        "stats": {"dspark": {"accepted_tokens": 2, "draft_len": 2, "gate_reason": "Enabled"}},
                    },
                }

        monkeypatch.setattr(dspark_mod, "EngineClient", _MockClient)
        monkeypatch.setattr("amiom_eval.cli.find_binary", lambda name, explicit=None: Path("/fake/amiom"))
        args = build_parser().parse_args(["dspark", *argv])
        dspark_mod.run_dspark(args, tmp_path)
        return recorded

    # Default: no --set context_length -> sweep clients receive context_length=8192.
    clients_default = _run(["--concurrencies", "1,16"])
    assert len(clients_default) == 4
    p_on, p_off, s_on, s_off = clients_default
    assert not any(kv.startswith("context_length=") for kv in p_on["opts"].sets)
    assert not any(kv.startswith("context_length=") for kv in p_off["opts"].sets)
    for sweep_client in (s_on, s_off):
        assert [kv for kv in sweep_client["opts"].sets if kv.startswith("context_length=")] == ["context_length=8192"]

    # Caller override: --set context_length=4096 is preserved without appending context_length=8192.
    clients_override = _run(["--concurrencies", "1,16", "--set", "context_length=4096"])
    assert len(clients_override) == 4
    for client in clients_override:
        assert [kv for kv in client["opts"].sets if kv.startswith("context_length=")] == ["context_length=4096"]
