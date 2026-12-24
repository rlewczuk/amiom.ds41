# SPDX-License-Identifier: Apache-2.0
"""Engine telemetry aggregation, /proc THP & IO probes, and post-Fill/stall gating."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

MAX_STALL_MS = 500.0


def _read_stat_comm_ppid(pid_dir: Path) -> tuple[str, int] | None:
    try:
        raw = (pid_dir / "stat").read_text(encoding="utf-8")
    except OSError:
        return None
    lpar = raw.find("(")
    rpar = raw.rfind(")")
    if lpar < 0 or rpar <= lpar:
        return None
    comm = raw[lpar + 1 : rpar]
    rest = raw[rpar + 2 :].split()
    if len(rest) < 2:
        return None
    try:
        ppid = int(rest[1])
    except ValueError:
        return None
    return comm, ppid


def _proc_matches_name(pid_dir: Path, comm: str, target_name: str) -> bool:
    if comm == target_name:
        return True
    try:
        cmdline = (pid_dir / "cmdline").read_bytes()
    except OSError:
        return False
    if not cmdline:
        return False
    argv0 = cmdline.split(b"\0", 1)[0].decode("utf-8", errors="replace")
    return Path(argv0).name == target_name


def resolve_engine_pid(root_pid: int, *, proc: Path = Path("/proc"), engine_name: str = "amiom") -> int:
    """Resolve the engine child PID under `root_pid` (e.g. `scripts/device-run`), falling back to `root_pid`."""
    children: dict[int, list[int]] = {}
    comms: dict[int, str] = {}
    try:
        entries = list(proc.iterdir())
    except OSError:
        return root_pid

    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        info = _read_stat_comm_ppid(entry)
        if info is None:
            continue
        comm, ppid = info
        comms[pid] = comm
        children.setdefault(ppid, []).append(pid)

    queue: deque[int] = deque(children.get(root_pid, ()))
    visited: set[int] = {root_pid}
    while queue:
        pid = queue.popleft()
        if pid in visited:
            continue
        visited.add(pid)
        if _proc_matches_name(proc / str(pid), comms.get(pid, ""), engine_name):
            return pid
        queue.extend(children.get(pid, ()))
    return root_pid


def read_anon_huge_pages_kb(pid: int, proc: Path = Path("/proc")) -> int | None:
    """Read `AnonHugePages` in kB from `/proc/<pid>/smaps_rollup`, or None if unavailable."""
    try:
        text = (proc / str(pid) / "smaps_rollup").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("AnonHugePages:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1])
                except ValueError:
                    return None
    return None


def read_proc_io(pid: int, proc: Path = Path("/proc")) -> dict[str, int] | None:
    """Read `/proc/<pid>/io` key-value counters into a dict, or None if unavailable."""
    try:
        text = (proc / str(pid) / "io").read_text(encoding="utf-8")
    except OSError:
        return None
    out: dict[str, int] = {}
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        if not sep:
            continue
        try:
            out[key.strip()] = int(val.strip())
        except ValueError:
            continue
    return out


def _ratio(num: int, den: int) -> float:
    return float(num / den) if den > 0 else 0.0


def aggregate_finals(
    finals: Sequence[dict[str, Any]],
    *,
    anon_huge_pages_kb: int | None = None,
    proc_io: dict[str, int] | None = None,
    host_cache_loaded: dict[str, Any] | None = None,
    ready_vram_allocated_bytes: int | None = None,
) -> dict[str, Any]:
    """Aggregate placement picks, separated SSD vs Engram bytes, DSpark, THP, VRAM, and stall telemetry."""
    routed = hot = host = host_cpu = host_pcie = loaned = offline = skipped = substituted = 0
    ssd_expert_bytes = engram_nvme_bytes = 0
    ssd_demand_bytes = ssd_promotion_bytes = ssd_prefetch_bytes = ssd_fill_bytes = ssd_cache_bytes = 0
    stall_ms_total = own_stall_ms_total = max_stall_ms = 0.0
    dspark_accepted = dspark_draft_len = 0
    dspark_reasons: list[str] = []
    vram_series: list[int] = []

    for f in finals:
        stats = f.get("stats") or {}
        routed += int(stats.get("routed_picks", 0) or 0)
        hot += int(stats.get("hot_picks", 0) or 0)
        host += int(stats.get("host_picks", 0) or 0)
        host_cpu += int(stats.get("host_cpu_picks", 0) or 0)
        host_pcie += int(stats.get("host_pcie_picks", 0) or 0)
        loaned += int(stats.get("loaned_picks", 0) or 0)
        offline += int(stats.get("offline_picks", 0) or 0)
        skipped += int(stats.get("skipped_picks", 0) or 0)
        substituted += int(stats.get("substituted_picks", 0) or 0)

        ssd_demand = int(stats.get("ssd_demand_bytes", 0) or 0)
        ssd_promo = int(stats.get("ssd_promotion_bytes", 0) or 0)
        ssd_pref = int(stats.get("ssd_prefetch_bytes", 0) or 0)
        ssd_fill = int(stats.get("ssd_fill_bytes", 0) or 0)
        ssd_cache = int(stats.get("ssd_cache_bytes", 0) or 0)
        ssd_demand_bytes += ssd_demand
        ssd_promotion_bytes += ssd_promo
        ssd_prefetch_bytes += ssd_pref
        ssd_fill_bytes += ssd_fill
        ssd_cache_bytes += ssd_cache

        if "ssd_expert_bytes" in stats and stats["ssd_expert_bytes"] is not None:
            ssd_expert_bytes += int(stats["ssd_expert_bytes"])
        else:
            ssd_expert_bytes += ssd_demand + ssd_promo + ssd_pref

        engram_nvme_bytes += int(stats.get("engram_nvme_bytes", 0) or 0)

        stall = float(stats.get("stall_ms", 0.0) or 0.0)
        own_stall = float(stats.get("own_stall_ms", 0.0) or 0.0)
        stall_ms_total += stall
        own_stall_ms_total += own_stall
        if stall > max_stall_ms:
            max_stall_ms = stall

        if "vram_allocated_bytes" in stats and stats["vram_allocated_bytes"] is not None:
            vram_series.append(int(stats["vram_allocated_bytes"]))

        dspark = stats.get("dspark") or {}
        dspark_accepted += int(dspark.get("accepted_tokens", 0) or 0)
        dspark_draft_len += int(dspark.get("draft_len", 0) or 0)
        reason = dspark.get("gate_reason")
        if reason:
            dspark_reasons.append(str(reason))

    vram_delta = 0
    if vram_series:
        baseline = ready_vram_allocated_bytes if ready_vram_allocated_bytes is not None else vram_series[0]
        vram_delta = max(0, max(vram_series) - baseline)

    collapse_chunks_failed: int | None = None
    thp_mapped_bytes: int | None = None
    hc_anon_huge_bytes: int | None = None
    if isinstance(host_cache_loaded, dict):
        if host_cache_loaded.get("collapse_chunks_failed") is not None:
            collapse_chunks_failed = int(host_cache_loaded["collapse_chunks_failed"])
        if host_cache_loaded.get("thp_mapped_bytes") is not None:
            thp_mapped_bytes = int(host_cache_loaded["thp_mapped_bytes"])
        if host_cache_loaded.get("anon_huge_bytes") is not None:
            hc_anon_huge_bytes = int(host_cache_loaded["anon_huge_bytes"])

    anon_huge_pct: float | None = None
    if thp_mapped_bytes and thp_mapped_bytes > 0:
        if hc_anon_huge_bytes is not None:
            anon_huge_pct = 100.0 * float(hc_anon_huge_bytes) / float(thp_mapped_bytes)
        elif anon_huge_pages_kb is not None:
            anon_huge_pct = 100.0 * float(anon_huge_pages_kb * 1024) / float(thp_mapped_bytes)

    return {
        "routed_picks": routed,
        "hot_picks": hot,
        "host_picks": host,
        "host_cpu_picks": host_cpu,
        "host_pcie_picks": host_pcie,
        "loaned_picks": loaned,
        "offline_picks": offline,
        "skipped_picks": skipped,
        "substituted_picks": substituted,
        "hot_share": _ratio(hot, routed),
        "host_share": _ratio(host, routed),
        "host_cpu_share": _ratio(host_cpu, routed),
        "host_pcie_share": _ratio(host_pcie, routed),
        "loaned_share": _ratio(loaned, routed),
        "offline_share": _ratio(offline, routed),
        "ssd_expert_bytes": ssd_expert_bytes,
        "engram_nvme_bytes": engram_nvme_bytes,
        "ssd_demand_bytes": ssd_demand_bytes,
        "ssd_promotion_bytes": ssd_promotion_bytes,
        "ssd_prefetch_bytes": ssd_prefetch_bytes,
        "ssd_fill_bytes": ssd_fill_bytes,
        "ssd_cache_bytes": ssd_cache_bytes,
        "stall_ms_total": stall_ms_total,
        "own_stall_ms_total": own_stall_ms_total,
        "max_stall_ms": max_stall_ms,
        "vram_allocated_bytes_ready": ready_vram_allocated_bytes,
        "vram_allocated_bytes_max": max(vram_series) if vram_series else None,
        "vram_allocated_bytes_delta": vram_delta,
        "collapse_chunks_failed": collapse_chunks_failed,
        "thp_mapped_bytes": thp_mapped_bytes,
        "anon_huge_bytes": hc_anon_huge_bytes,
        "anon_huge_pct": anon_huge_pct,
        "dspark": {
            "accepted_tokens": dspark_accepted,
            "draft_len": dspark_draft_len,
            "gate_reason": dspark_reasons[-1] if dspark_reasons else "DisabledByConfig",
            "gate_reasons": dspark_reasons,
        },
        "anon_huge_pages_kb": anon_huge_pages_kb,
        "proc_io": proc_io,
    }


def evaluate_telemetry_gates(
    summary: dict[str, Any],
    *,
    check_thp: bool = True,
    max_stall_ms: float = MAX_STALL_MS,
    require_zero_ssd_expert_bytes: bool = True,
    require_zero_offline_picks: bool = True,
    require_engram_nvme_bytes: bool = False,
    require_zero_vram_growth: bool = True,
) -> dict[str, Any]:
    """Evaluate THP, H2D/KFD stall, VRAM stability, and post-Fill zero-SSD-expert-read gates.

    `engram_nvme_bytes` is tracked separately and never fails the SSD expert-read gate.
    """
    failures: list[str] = []
    checks: dict[str, bool] = {}

    ssd_bytes = int(summary.get("ssd_expert_bytes", 0) or 0)
    if require_zero_ssd_expert_bytes:
        ok_ssd = ssd_bytes == 0
        checks["post_fill_ssd_expert_bytes_zero"] = ok_ssd
        if not ok_ssd:
            failures.append(f"post-Fill ssd_expert_bytes={ssd_bytes} > 0")

    if require_zero_offline_picks:
        offline = int(summary.get("offline_picks", 0) or 0)
        ok_offline = offline == 0
        checks["post_fill_offline_picks_zero"] = ok_offline
        if not ok_offline:
            failures.append(f"post-Fill offline_picks={offline} > 0")

    if require_engram_nvme_bytes:
        engram_bytes = int(summary.get("engram_nvme_bytes", 0) or 0)
        ok_engram = engram_bytes > 0
        checks["engram_nvme_bytes_positive"] = ok_engram
        if not ok_engram:
            failures.append(f"engram_nvme_bytes={engram_bytes} (expected > 0)")

    if require_zero_vram_growth:
        vram_delta = int(summary.get("vram_allocated_bytes_delta", 0) or 0)
        ok_vram = vram_delta == 0
        checks["zero_vram_growth"] = ok_vram
        if not ok_vram:
            failures.append(f"vram_allocated_bytes grew by {vram_delta} B")

    stall = float(summary.get("max_stall_ms", 0.0) or 0.0)
    ok_stall = stall <= max_stall_ms
    checks["stall_ms_within_limit"] = ok_stall
    if not ok_stall:
        failures.append(f"max stall_ms={stall:.2f} > {max_stall_ms:.2f}")

    if check_thp:
        thp_kb = summary.get("anon_huge_pages_kb")
        ok_thp = thp_kb is not None and int(thp_kb) > 0
        checks["thp_anon_huge_pages_positive"] = ok_thp
        if not ok_thp:
            failures.append(f"AnonHugePages={thp_kb} (expected > 0 kB)")

        collapse_failed = summary.get("collapse_chunks_failed")
        if collapse_failed is not None:
            ok_collapse = int(collapse_failed) == 0
            checks["thp_collapse_zero_failures"] = ok_collapse
            if not ok_collapse:
                failures.append(f"collapse_chunks_failed={collapse_failed} > 0")

        anon_pct = summary.get("anon_huge_pct")
        if anon_pct is not None:
            ok_pct = float(anon_pct) >= 95.0
            checks["thp_anon_huge_pct_95"] = ok_pct
            if not ok_pct:
                failures.append(f"AnonHugePages={anon_pct:.2f}% < 95.0% of mapped Host Cache")

    return {
        "passed": len(failures) == 0,
        "checks": checks,
        "failures": failures,
    }
