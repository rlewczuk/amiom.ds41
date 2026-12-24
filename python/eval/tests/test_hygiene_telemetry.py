# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for hygiene.py and telemetry.py using synthetic /proc and /sys trees."""

from __future__ import annotations

from pathlib import Path

import pytest

from amiom_eval.hygiene import (
    IO_FULL_AVG60_MAX,
    LOAD1_MAX,
    GateTimeout,
    check,
    drop_model_caches,
    gguf_shards,
    machine_state,
    prepare,
)
from amiom_eval.telemetry import (
    MAX_STALL_MS,
    aggregate_finals,
    evaluate_telemetry_gates,
    read_anon_huge_pages_kb,
    read_proc_io,
    resolve_engine_pid,
)


def _make_proc(
    root: Path,
    *,
    load1: float = 1.5,
    io_avg10: float = 0.2,
    io_avg60: float = 0.5,
    procs: list[tuple[int, int, str, str, list[str]]] | None = None,
) -> tuple[Path, Path]:
    proc = root / "proc"
    sys = root / "sys"
    (proc / "pressure").mkdir(parents=True, exist_ok=True)
    (proc / "loadavg").write_text(f"{load1:.2f} 1.00 0.80 1/100 1234\n")
    (proc / "pressure" / "io").write_text(
        f"some avg10={io_avg10:.2f} avg60={io_avg60:.2f} avg300=0.10 total=100\n"
        f"full avg10={io_avg10:.2f} avg60={io_avg60:.2f} avg300=0.10 total=50\n"
    )
    (proc / "meminfo").write_text("MemTotal:       259000000 kB\nCached:         1024000 kB\n")
    (proc / "cpuinfo").write_text("processor\t: 0\nmodel name\t: AMD Ryzen Threadripper PRO 3945WX\n")
    nvme = sys / "class" / "nvme" / "nvme0" / "hwmon0"
    nvme.mkdir(parents=True, exist_ok=True)
    (nvme / "temp1_input").write_text("42500\n")

    for pid, ppid, comm, state, argv in procs or []:
        pdir = proc / str(pid)
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        (pdir / "comm").write_text(f"{comm}\n")
        (pdir / "stat").write_text(f"{pid} ({comm}) {state} {ppid} 1 1 0 -1 0\n")
    return proc, sys


def test_hygiene_thresholds_match_gpu3_gpu4_spec():
    assert LOAD1_MAX == 12.0
    assert IO_FULL_AVG60_MAX == 5.0


def test_hygiene_quiet_machine_passes_and_reads_state(tmp_path: Path):
    proc, sys = _make_proc(tmp_path, load1=11.9, io_avg60=4.9, procs=[(100, 1, "python3", "R", ["python3", "amiom-eval"])])
    res = check(proc=proc, sys=sys, pid=100)
    assert res.quiet is True
    assert res.busy == []
    assert res.state["load1"] == pytest.approx(11.9)
    assert res.state["io_full_avg60"] == pytest.approx(4.9)
    assert res.state["cached"] == 1024000 * 1024
    assert res.state["nvme_temp_c"] == {"nvme0": 42.5}


def test_hygiene_rejects_high_load_and_high_io(tmp_path: Path):
    proc_load, sys_load = _make_proc(tmp_path / "l", load1=12.0, io_avg60=0.5)
    assert check(proc=proc_load, sys=sys_load, pid=999).quiet is False

    proc_io, sys_io = _make_proc(tmp_path / "i", load1=2.0, io_avg60=5.0)
    assert check(proc=proc_io, sys=sys_io, pid=999).quiet is False


def test_hygiene_detects_competing_busy_processes_but_ignores_idle_wrappers(tmp_path: Path):
    procs = [
        (100, 1, "python3", "R", ["python3", "amiom-eval"]),
        (200, 1, "clang++", "R", ["clang++", "-O2", "foo.cpp"]),
        (300, 1, "device-run", "S", ["bash", "scripts/device-run", "--gpus", "1"]),
        (301, 300, "flock", "S", ["flock", "gpu0.lock"]),
    ]
    proc, sys = _make_proc(tmp_path, load1=1.0, io_avg60=0.1, procs=procs)
    res = check(proc=proc, sys=sys, pid=100)
    assert res.quiet is False
    assert len(res.busy) == 1
    assert "200 clang++" in res.busy[0]

    # Without the busy clang++, sleeping device-run + flock is considered idle
    proc2, sys2 = _make_proc(tmp_path / "idle", load1=1.0, io_avg60=0.1, procs=[procs[0], procs[2], procs[3]])
    res2 = check(proc=proc2, sys=sys2, pid=100)
    assert res2.quiet is True


def test_hygiene_gguf_shards_and_cold_prepare(tmp_path: Path):
    s1 = tmp_path / "model-00001-of-00002.gguf"
    s2 = tmp_path / "model-00002-of-00002.gguf"
    engram = tmp_path / "engram.gguf"
    s1.write_bytes(b"a" * 64)
    s2.write_bytes(b"b" * 128)
    engram.write_bytes(b"c" * 32)

    assert gguf_shards(s1) == [s1, s2]
    assert gguf_shards(engram) == [engram]

    files, nbytes = drop_model_caches(model=s1, engram_file=engram, drafter="embedded")
    assert files == 3
    assert nbytes == 64 + 128 + 32

    proc, sys = _make_proc(tmp_path / "p", load1=1.0, io_avg60=0.2)
    start_state = prepare([s1, s2, engram], limit_s=1.0, poll_s=0.05, proc=proc, sys=sys)
    assert start_state["cold"] is True
    assert start_state["fadvised_files"] == 3
    assert start_state["fadvised_bytes"] == 64 + 128 + 32

    # Busy machine hits GateTimeout
    proc_busy, sys_busy = _make_proc(tmp_path / "busy", load1=20.0, io_avg60=0.2)
    with pytest.raises(GateTimeout):
        prepare([s1], limit_s=0.0, poll_s=0.01, proc=proc_busy, sys=sys_busy)

    ms = machine_state(proc=proc, sys=sys)
    assert "time" in ms and "load1" in ms


def test_telemetry_proc_probes_smaps_rollup_and_io(tmp_path: Path):
    proc = tmp_path / "proc"
    pdir = proc / "4242"
    pdir.mkdir(parents=True)
    (pdir / "smaps_rollup").write_text(
        "5555-7fff ---p 00000000 00:00 0 [rollup]\n"
        "Rss:              524288 kB\n"
        "AnonHugePages:    262144 kB\n"
    )
    (pdir / "io").write_text(
        "rchar: 10000\n"
        "wchar: 2000\n"
        "read_bytes: 4096\n"
        "write_bytes: 0\n"
    )

    assert read_anon_huge_pages_kb(4242, proc=proc) == 262144
    io_info = read_proc_io(4242, proc=proc)
    assert io_info == {"rchar": 10000, "wchar": 2000, "read_bytes": 4096, "write_bytes": 0}
    assert read_anon_huge_pages_kb(999999, proc=proc) is None


def test_telemetry_resolve_engine_pid_through_device_run_wrapper(tmp_path: Path):
    from types import SimpleNamespace

    from amiom_eval.client import EngineClient, EngineOptions

    proc, _ = _make_proc(
        tmp_path,
        procs=[
            (1000, 1, "device-run", "S", ["bash", "scripts/device-run", "--all-gpus", "--", "build/amiom"]),
            (1001, 1000, "bash", "S", ["bash", "scripts/device-run"]),
            (1005, 1001, "amiom", "R", ["build/amiom", "--model", "m.gguf"]),
            (2000, 1, "amiom", "R", ["build/amiom", "--other"]),
        ],
    )
    (proc / "1000" / "smaps_rollup").write_text("AnonHugePages:         0 kB\n")
    (proc / "1000" / "io").write_text("rchar: 100\nread_bytes: 0\n")
    (proc / "1005" / "smaps_rollup").write_text("AnonHugePages:    262144 kB\n")
    (proc / "1005" / "io").write_text("rchar: 999999\nread_bytes: 8192\n")

    # Resolves descendant amiom PID (1005), not the unrelated amiom PID (2000) or wrapper (1000)
    assert resolve_engine_pid(1000, proc=proc, engine_name="amiom") == 1005
    # Unwrapped amiom PID resolves to itself
    assert resolve_engine_pid(2000, proc=proc, engine_name="amiom") == 2000

    client = EngineClient(EngineOptions(engine=Path("build/amiom"), fake_backend=False))
    client._proc = SimpleNamespace(pid=1000)  # type: ignore[assignment]
    thp_kb, io_info = client.sample_proc(proc=proc)
    assert thp_kb == 262144
    assert io_info == {"rchar": 999999, "read_bytes": 8192}


def test_telemetry_aggregates_and_gates_ssd_vs_engram_thp_and_stall():
    assert MAX_STALL_MS == 500.0
    finals = [
        {
            "stats": {
                "routed_picks": 100,
                "hot_picks": 60,
                "host_picks": 40,
                "host_cpu_picks": 10,
                "host_pcie_picks": 25,
                "loaned_picks": 5,
                "offline_picks": 0,
                "ssd_expert_bytes": 0,
                "engram_nvme_bytes": 1_048_576,
                "stall_ms": 120.5,
                "own_stall_ms": 80.0,
                "dspark": {"accepted_tokens": 12, "draft_len": 16, "gate_reason": "Active"},
            }
        }
    ]
    agg = aggregate_finals(finals, anon_huge_pages_kb=262144)
    assert agg["hot_share"] == pytest.approx(0.6)
    assert agg["host_cpu_share"] == pytest.approx(0.1)
    assert agg["host_pcie_share"] == pytest.approx(0.25)
    assert agg["loaned_share"] == pytest.approx(0.05)
    assert agg["ssd_expert_bytes"] == 0
    assert agg["engram_nvme_bytes"] == 1_048_576
    assert agg["max_stall_ms"] == pytest.approx(120.5)
    assert agg["dspark"]["accepted_tokens"] == 12

    # Passes even when engram_nvme_bytes > 0 because ssd_expert_bytes == 0
    gate_ok = evaluate_telemetry_gates(agg, check_thp=True)
    assert gate_ok["passed"] is True
    assert gate_ok["failures"] == []

    # Fails when ssd_expert_bytes > 0
    agg_ssd = dict(agg, ssd_expert_bytes=4096)
    gate_ssd = evaluate_telemetry_gates(agg_ssd, check_thp=True)
    assert gate_ssd["passed"] is False
    assert any("ssd_expert_bytes" in f for f in gate_ssd["failures"])

    # Fails when max_stall_ms > 500
    agg_stall = dict(agg, max_stall_ms=501.0)
    gate_stall = evaluate_telemetry_gates(agg_stall, check_thp=True)
    assert gate_stall["passed"] is False
    assert any("stall_ms" in f for f in gate_stall["failures"])

    # Fails when AnonHugePages == 0 and check_thp=True, passes when check_thp=False
    agg_no_thp = dict(agg, anon_huge_pages_kb=0)
    assert evaluate_telemetry_gates(agg_no_thp, check_thp=True)["passed"] is False
    assert evaluate_telemetry_gates(agg_no_thp, check_thp=False)["passed"] is True


def test_telemetry_gates_offline_picks_engram_thp_ratio_and_vram_growth():
    finals = [
        {
            "stats": {
                "routed_picks": 100,
                "hot_picks": 80,
                "host_picks": 20,
                "offline_picks": 0,
                "ssd_expert_bytes": 0,
                "engram_nvme_bytes": 65536,
                "stall_ms": 10.0,
                "vram_allocated_bytes": 1_000_000,
            }
        },
        {
            "stats": {
                "routed_picks": 100,
                "hot_picks": 80,
                "host_picks": 20,
                "offline_picks": 0,
                "ssd_expert_bytes": 0,
                "engram_nvme_bytes": 65536,
                "stall_ms": 12.0,
                "vram_allocated_bytes": 1_000_000,
            }
        },
    ]
    hc_event = {
        "collapse_chunks_failed": 0,
        "thp_mapped_bytes": 100 * 1024 * 1024,
        "anon_huge_bytes": 98 * 1024 * 1024,
    }
    agg = aggregate_finals(
        finals,
        anon_huge_pages_kb=98 * 1024,
        host_cache_loaded=hc_event,
        ready_vram_allocated_bytes=1_000_000,
    )
    assert agg["vram_allocated_bytes_delta"] == 0
    assert agg["collapse_chunks_failed"] == 0
    assert agg["anon_huge_pct"] == pytest.approx(98.0)

    ok = evaluate_telemetry_gates(agg, check_thp=True, require_engram_nvme_bytes=True)
    assert ok["passed"] is True

    # Offline picks > 0 fails
    bad_offline = dict(agg, offline_picks=1)
    assert evaluate_telemetry_gates(bad_offline, check_thp=True)["passed"] is False

    # Engram NVMe == 0 fails when required
    bad_engram = dict(agg, engram_nvme_bytes=0)
    assert evaluate_telemetry_gates(bad_engram, check_thp=True, require_engram_nvme_bytes=True)["passed"] is False

    # THP < 95% or collapse_chunks_failed > 0 fails
    bad_thp_ratio = dict(agg, anon_huge_pct=90.0)
    assert evaluate_telemetry_gates(bad_thp_ratio, check_thp=True)["passed"] is False
    bad_collapse = dict(agg, collapse_chunks_failed=1)
    assert evaluate_telemetry_gates(bad_collapse, check_thp=True)["passed"] is False

    # VRAM growth > 0 fails
    bad_vram = dict(agg, vram_allocated_bytes_delta=4096)
    assert evaluate_telemetry_gates(bad_vram, check_thp=True)["passed"] is False

    # Host Cache anon_huge_bytes takes precedence over process-wide smaps_rollup AnonHugePages
    hc_partial = {
        "collapse_chunks_failed": 0,
        "thp_mapped_bytes": 100 * 1024 * 1024,
        "anon_huge_bytes": 90 * 1024 * 1024,
    }
    agg_partial = aggregate_finals(
        finals,
        anon_huge_pages_kb=150 * 1024,  # process-wide THP inflated by non-Host-Cache allocations
        host_cache_loaded=hc_partial,
        ready_vram_allocated_bytes=1_000_000,
    )
    assert agg_partial["anon_huge_pct"] == pytest.approx(90.0)
    assert evaluate_telemetry_gates(agg_partial, check_thp=True)["passed"] is False

    # Falls back to process-wide smaps_rollup when hc_anon_huge_bytes is absent
    hc_no_bytes = {
        "collapse_chunks_failed": 0,
        "thp_mapped_bytes": 100 * 1024 * 1024,
    }
    agg_fallback = aggregate_finals(
        finals,
        anon_huge_pages_kb=96 * 1024,
        host_cache_loaded=hc_no_bytes,
        ready_vram_allocated_bytes=1_000_000,
    )
    assert agg_fallback["anon_huge_pct"] == pytest.approx(96.0)
    assert evaluate_telemetry_gates(agg_fallback, check_thp=True)["passed"] is True
